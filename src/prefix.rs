//! Saved prompt prefixes for `inkling serve`: conversations parked in memory, and cartridges (shared openings) on disk.
//!
//! A restore is exact. The full-attention K/V rows of a prefix never change once written; the sliding-window rings and the
//! convolution state do, so they are only known at a `Point`, where they were copied. A prefix is reusable only up to a point,
//! and only if every token up to it is the same. Prefill results don't depend on where a prompt is split, so continuing from a
//! point gives the same logits, bit for bit, as prefilling everything.
//!
//! Cartridges are keyed by everything the bits depend on (`Key`): this binary, the model file, the GPU, the OS build, the K/V
//! format and the INK_* settings. Any difference is a miss. They hold prompt text as tokens and its K/V: the folder is created
//! private (0700) and the files 0600.

use crate::engine::Engine;
use std::io::{Read, Seek, Write};
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// (conv state, sliding-window rings) after some position
pub type State = Arc<(Vec<u8>, Vec<u8>)>;

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Kind { Head, Split, Last, End }

/// the state after the first `n` tokens
#[derive(Clone)]
pub struct Point { pub n: usize, pub kind: Kind, pub state: State }

impl Point { fn bytes(&self) -> usize { self.state.0.len() + self.state.1.len() } }

/// Add a point, replacing the one of its kind: a conversation keeps at most one of each.
pub fn add_point(points: &mut Vec<Point>, p: Point) {
    points.retain(|q| q.kind != p.kind && q.n != p.n);
    points.push(p);
}

/// The deepest point whose tokens `toks` starts with (and goes past).
pub fn best_point<'a>(points: &'a [Point], have: &[u32], toks: &[u32]) -> Option<&'a Point> {
    points.iter().filter(|p| p.n < toks.len() && p.n <= have.len() && toks[..p.n] == have[..p.n]).max_by_key(|p| p.n)
}

pub fn common(a: &[u32], b: &[u32]) -> usize { a.iter().zip(b).take_while(|(x, y)| x == y).count() }

/// a parked conversation: its tokens, their full-attention K/V rows, and the points it can be resumed from
pub struct Slot { pub toks: Vec<u32>, pub kv: Arc<Vec<u8>>, pub points: Vec<Point>, used: u64 }

impl Slot { fn bytes(&self) -> usize { self.kv.len() + self.points.iter().map(Point::bytes).sum::<usize>() } }

/// a slot on its way into the engine
pub struct Loaded { have: usize, kv: Arc<Vec<u8>>, pub points: Vec<Point>, n: usize }

impl Loaded {
    /// Put it into the engine, which then holds the first n tokens. GPU idle.
    pub fn apply(self, eng: &Engine) -> Vec<Point> {
        eng.load_full(&self.kv, self.have, self.n);
        eng.restore(&self.points.iter().find(|p| p.n == self.n).expect("the point found").state);
        self.points
    }
}

pub struct Cache { pub slots: Vec<Slot>, budget: usize, clock: u64, disk: Option<Disk> }

impl Cache {
    /// From INKSERVE_CACHE_GB (memory, default 4; 0 = off) and INKSERVE_CACHE_DIR (cartridges; off when unset),
    /// INKSERVE_CACHE_DISK_GB (default 8).
    pub fn from_env(eng: &Engine, model: &str) -> Cache {
        let gb = |k: &str, d: f64| (std::env::var(k).ok().and_then(|v| v.parse::<f64>().ok()).filter(|v| v.is_finite() && *v >= 0.0).unwrap_or(d) * (1u64 << 30) as f64) as usize;
        let budget = if eng.has_tier() { 0 } else { gb("INKSERVE_CACHE_GB", 4.0) };
        let dir = std::env::var("INKSERVE_CACHE_DIR").ok().filter(|d| !d.is_empty() && budget > 0);
        let disk = dir.and_then(|d| match Disk::open(eng, model, Path::new(&d), gb("INKSERVE_CACHE_DISK_GB", 8.0) as u64) {
            Ok(d) => Some(d),
            Err(e) => { eprintln!("[serve] no cartridges: {d}: {e}"); None }
        });
        Cache { slots: Vec::new(), budget, clock: 0, disk }
    }
    pub fn on(&self) -> bool { self.budget > 0 }

    /// Park a conversation. Slots it extends are superseded; the least recently used go when over budget.
    pub fn park(&mut self, eng: &Engine, toks: &[u32], points: &[Point]) {
        let Some(n) = points.iter().map(|p| p.n).max() else { return };
        if !self.on() { return; }
        let size = eng.full_bytes(n) + points.iter().map(Point::bytes).sum::<usize>();
        if size > self.budget { return; }
        self.insert(toks[..n].to_vec(), |budget_ok| budget_ok.then(|| Arc::new(eng.save_full(n))), points.to_vec(), size);
    }
    fn insert(&mut self, toks: Vec<u32>, kv: impl FnOnce(bool) -> Option<Arc<Vec<u8>>>, points: Vec<Point>, size: usize) {
        self.slots.retain(|s| !(toks.starts_with(&s.toks) && s.points.iter().all(|p| points.iter().any(|q| q.n == p.n))));
        // make room first, so memory stays within the budget while copying
        while self.slots.iter().map(Slot::bytes).sum::<usize>() + size > self.budget {
            let Some(i) = (0..self.slots.len()).min_by_key(|&i| self.slots[i].used) else { break };
            self.slots.swap_remove(i);
        }
        self.clock += 1;
        if let Some(kv) = kv(size <= self.budget) { self.slots.push(Slot { toks, kv, points, used: self.clock }); }
    }

    /// The slot with the deepest usable point beyond `min` tokens: (slot index, its n).
    pub fn find(&self, toks: &[u32], min: usize) -> Option<(usize, usize)> {
        self.slots.iter().enumerate().filter_map(|(i, s)| best_point(&s.points, &s.toks, toks).map(|p| (i, p.n)))
            .filter(|&(_, n)| n > min).max_by_key(|&(i, n)| (n, self.slots[i].used))
    }
    /// Take what resuming slot `i` at its point `n` needs. A slot resumed at its deepest point moves out of the cache (it is about
    /// to be live); otherwise it stays, as another conversation branched off it.
    pub fn take(&mut self, i: usize, n: usize) -> Loaded {
        self.clock += 1;
        self.slots[i].used = self.clock;
        let s = &self.slots[i];
        let l = Loaded { have: s.toks.len(), kv: s.kv.clone(), points: s.points.iter().filter(|p| p.n <= n).cloned().collect(), n };
        if s.points.iter().all(|p| p.n <= n) { self.slots.swap_remove(i); }
        l
    }
    /// Longest prefix `toks` shares with any slot.
    pub fn shared(&self, toks: &[u32]) -> usize { self.slots.iter().map(|s| common(&s.toks, toks)).max().unwrap_or(0) }

    /// Bring a cartridge that reaches past `min` tokens of `toks` into a slot, if there is one.
    pub fn from_disk(&mut self, eng: &Engine, toks: &[u32], min: usize) -> bool {
        let Some(d) = &mut self.disk else { return false };
        let Some((head, kv, state)) = d.load(eng, toks, min) else { return false };
        let size = kv.len() + state.0.len() + state.1.len();
        if size > self.budget { return false; }
        let n = head.len();
        self.insert(head, |_| Some(Arc::new(kv)), vec![Point { n, kind: Kind::Head, state: Arc::new(state) }], size);
        true
    }
    /// Save the first `p.n` tokens as a cartridge (in the background), unless there already is one. GPU idle.
    pub fn to_disk(&mut self, eng: &Engine, toks: &[u32], p: &Point) {
        if let Some(d) = &mut self.disk { d.save(eng, &toks[..p.n], p); }
    }
    pub fn flush(&mut self) { if let Some(d) = &mut self.disk { d.flush(); } }
}

// ----------------------------------------------------------------------------- cartridges on disk
/// word-wise 64-bit hash (two lanes of multiply-rotate): an integrity check against truncation and bit rot, not a signature
fn hash64(seed: u64, data: &[u8]) -> u64 {
    let (mut a, mut b) = (seed ^ 0x9E37_79B9_7F4A_7C15, seed.rotate_left(32) ^ 0xC2B2_AE3D_27D4_EB4F);
    let mut it = data.chunks_exact(16);
    for c in &mut it {
        a = (a ^ u64::from_le_bytes(c[..8].try_into().unwrap())).wrapping_mul(0x9FB2_1C65_1E98_DF25).rotate_left(29);
        b = (b ^ u64::from_le_bytes(c[8..].try_into().unwrap())).wrapping_mul(0xD6E8_FEB8_6659_FD93).rotate_left(31);
    }
    for &x in it.remainder() { a = (a ^ x as u64).wrapping_mul(0x0000_0100_0000_01B3); }
    let mut h = a ^ b.rotate_left(17) ^ data.len() as u64;
    for m in [0xFF51_AFD7_ED55_8CCDu64, 0xC4CE_B9FE_1A85_EC53] { h ^= h >> 33; h = h.wrapping_mul(m); }
    h ^ (h >> 33)
}

const MAGIC: &[u8; 8] = b"INKPFX01";
const HEAD: usize = 64;      // magic, key, tokens, cs, swa, kv bytes, payload hash, header hash

struct Entry { path: PathBuf, toks: Vec<u32> }
struct Disk { dir: PathBuf, key: u64, limit: u64, entries: Vec<Entry>, writer: Option<std::thread::JoinHandle<()>> }

impl Disk {
    fn open(eng: &Engine, model: &str, dir: &Path, limit: u64) -> std::io::Result<Disk> {
        std::fs::DirBuilder::new().recursive(true).mode(0o700).create(dir)?;
        if std::fs::metadata(dir)?.permissions().mode() & 0o077 != 0 {
            return Err(std::io::Error::other("the folder must be private (chmod 700): cartridges hold prompt contents"));
        }
        let mut d = Disk { dir: dir.into(), key: key(eng, model)?, limit, entries: Vec::new(), writer: None };
        for f in std::fs::read_dir(dir)?.flatten() {
            let p = f.path();
            if p.extension().is_some_and(|e| e == "inkpfx") {
                if let Some(toks) = d.read_tokens(&p) { d.entries.push(Entry { path: p, toks }); }
            }
        }
        eprintln!("[serve] {} cartridges in {}", d.entries.len(), dir.display());
        Ok(d)
    }
    /// the tokens of a cartridge made under the same key, if its header is sound
    fn read_tokens(&self, p: &Path) -> Option<Vec<u32>> {
        let mut f = std::fs::File::open(p).ok()?;
        let h = self.header(&mut f)?;
        let mut b = vec![0u8; h.n * 4];
        f.read_exact(&mut b).ok()?;
        Some(b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect())
    }
    fn header(&self, f: &mut std::fs::File) -> Option<Header> {
        let mut b = [0u8; HEAD];
        f.read_exact(&mut b).ok()?;
        let w = |i: usize| u64::from_le_bytes(b[8 * i..8 * i + 8].try_into().unwrap());
        if &b[..8] != MAGIC || w(1) != self.key || w(7) != hash64(1, &b[..56]) { return None; }
        let h = Header { n: w(2) as usize, cs: w(3) as usize, swa: w(4) as usize, kv: w(5) as usize, sum: w(6) };
        let len = f.metadata().ok()?.len();
        let total = [4usize.checked_mul(h.n)?, h.cs, h.swa, h.kv].iter().try_fold(HEAD, |a, &x| a.checked_add(x))?;
        (len == total as u64).then_some(h)
    }
    #[allow(clippy::type_complexity)]
    fn load(&mut self, eng: &Engine, toks: &[u32], min: usize) -> Option<(Vec<u32>, Vec<u8>, (Vec<u8>, Vec<u8>))> {
        loop {
            let i = (0..self.entries.len()).filter(|&i| { let t = &self.entries[i].toks; t.len() > min && t.len() < toks.len() && toks.starts_with(t) })
                .max_by_key(|&i| self.entries[i].toks.len())?;
            let e = &self.entries[i];
            if let Some((kv, state)) = self.read(eng, e) {
                if let Ok(f) = std::fs::File::options().append(true).open(&e.path) { let _ = f.set_modified(std::time::SystemTime::now()); }      // recently used
                return Some((e.toks.clone(), kv, state));
            }
            let e = self.entries.swap_remove(i);
            eprintln!("[serve] unusable cartridge removed: {}", e.path.display());
            let _ = std::fs::remove_file(&e.path);
        }
    }
    fn read(&self, eng: &Engine, e: &Entry) -> Option<(Vec<u8>, (Vec<u8>, Vec<u8>))> {
        let mut f = std::fs::File::open(&e.path).ok()?;
        let h = self.header(&mut f)?;
        let (cs, swa) = eng.state_bytes();
        if h.n != e.toks.len() || h.cs != cs || h.swa != swa || h.kv != eng.full_bytes(h.n) { return None; }
        f.seek(std::io::SeekFrom::Start(HEAD as u64)).ok()?;
        let mut sum = 2u64;
        let mut part = |len: usize| -> Option<Vec<u8>> { let mut b = vec![0u8; len]; f.read_exact(&mut b).ok()?; sum = hash64(sum, &b); Some(b) };
        let (t, c, s, k) = (part(4 * h.n)?, part(cs)?, part(swa)?, part(h.kv)?);
        let same = t.chunks_exact(4).zip(&e.toks).all(|(b, &x)| u32::from_le_bytes(b.try_into().unwrap()) == x);
        (same && sum == h.sum).then_some((k, (c, s)))
    }
    fn save(&mut self, eng: &Engine, toks: &[u32], p: &Point) {
        if self.entries.iter().any(|e| e.toks == toks) { return; }
        self.flush();
        let kv = eng.save_full(p.n);
        let tb: Vec<u8> = toks.iter().flat_map(|t| t.to_le_bytes()).collect();
        let total = (HEAD + tb.len() + p.bytes() + kv.len()) as u64;
        if total > self.limit { return; }
        self.trim(self.limit - total);
        let path = self.dir.join(format!("{:016x}{:016x}.inkpfx", self.key, hash64(3, &tb)));
        self.entries.push(Entry { path: path.clone(), toks: toks.to_vec() });
        let (key, state) = (self.key, p.state.clone());
        self.writer = Some(std::thread::spawn(move || {
            let mut sum = 2u64;
            for b in [&tb, &state.0, &state.1, &kv] { sum = hash64(sum, b); }
            let mut h = MAGIC.to_vec();
            for x in [key, (tb.len() / 4) as u64, state.0.len() as u64, state.1.len() as u64, kv.len() as u64, sum] { h.extend(x.to_le_bytes()); }
            h.extend(hash64(1, &h).to_le_bytes());
            let tmp = path.with_extension(format!("tmp{}", std::process::id()));
            let write = || -> std::io::Result<()> {
                let mut f = std::fs::File::options().write(true).create_new(true).mode(0o600).open(&tmp)?;
                for b in [&h, &tb, &state.0, &state.1, &kv] { f.write_all(b)?; }
                f.sync_all()?;
                std::fs::rename(&tmp, &path)
            };
            if let Err(e) = write() { eprintln!("[serve] cartridge not saved: {e}"); let _ = std::fs::remove_file(&tmp); }
        }));
    }
    fn flush(&mut self) { if let Some(w) = self.writer.take() { let _ = w.join(); } }
    /// Delete the least recently used cartridges (of any key: stale ones age out) until at most `keep` bytes are left.
    fn trim(&mut self, keep: u64) {
        let mut fs: Vec<(std::time::SystemTime, u64, PathBuf)> = std::fs::read_dir(&self.dir).into_iter().flatten().flatten()
            .filter(|f| f.path().extension().is_some_and(|e| e == "inkpfx"))
            .filter_map(|f| { let m = f.metadata().ok()?; Some((m.modified().ok()?, m.len(), f.path())) }).collect();
        fs.sort();
        let mut total: u64 = fs.iter().map(|f| f.1).sum();
        for (_, len, p) in fs {
            if total <= keep { break; }
            if std::fs::remove_file(&p).is_ok() { total -= len; self.entries.retain(|e| e.path != p); }
        }
    }
}
struct Header { n: usize, cs: usize, swa: usize, kv: usize, sum: u64 }

/// Everything the saved bits depend on besides the tokens.
fn key(eng: &Engine, model: &str) -> std::io::Result<u64> {
    let mut h = hash64(0, &std::fs::read(std::env::current_exe()?)?);
    let mut f = std::fs::File::open(model)?;
    let m = f.metadata()?;
    let mt = m.modified()?.duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos());
    let mut head = vec![0u8; (4usize << 20).min(m.len() as usize)];
    f.read_exact(&mut head)?;
    h = hash64(h, &head);
    let mut s = format!("{} {} {} {} {}", m.len(), mt, eng.gpu_name(), os_build(), eng.kv8);
    let mut env: Vec<(String, String)> = std::env::vars_os().filter_map(|(k, v)| Some((k.into_string().ok()?, v.to_string_lossy().into_owned())))
        .filter(|(k, _)| k.starts_with("INK_")).collect();
    env.sort();
    for (k, v) in env { s += &format!(" {k}={v}"); }
    Ok(hash64(h, s.as_bytes()))
}
fn os_build() -> String {
    let mut b = [0u8; 64];
    let mut n = b.len();
    let r = unsafe { libc::sysctlbyname(c"kern.osversion".as_ptr(), b.as_mut_ptr() as *mut _, &mut n, std::ptr::null_mut(), 0) };
    if r == 0 { String::from_utf8_lossy(&b[..n.min(64)]).into_owned() } else { String::new() }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn pt(n: usize, kind: Kind) -> Point { Point { n, kind, state: Arc::new((vec![0; 8], vec![0; 8])) } }
    fn cache(budget: usize) -> Cache { Cache { slots: Vec::new(), budget, clock: 0, disk: None } }
    fn put(c: &mut Cache, toks: &[u32], points: Vec<Point>, kv: usize) {
        let size = kv + points.iter().map(Point::bytes).sum::<usize>();
        c.insert(toks.to_vec(), |ok| ok.then(|| Arc::new(vec![0; kv])), points, size);
    }
    #[test]
    fn points_need_every_token_and_a_next_one() {
        let have = [1, 2, 3, 4, 5];
        let ps = [pt(2, Kind::Head), pt(4, Kind::Last)];
        assert_eq!(best_point(&ps, &have, &[1, 2, 3, 4, 9]).unwrap().n, 4);
        assert_eq!(best_point(&ps, &have, &[1, 2, 3, 9, 9]).unwrap().n, 2);
        assert_eq!(best_point(&ps, &have, &[1, 2, 3, 4]).unwrap().n, 2);       // nothing left to prefill at 4
        assert!(best_point(&ps, &have, &[1, 9, 3, 4, 5]).is_none());
        assert!(best_point(&ps, &have[..1], &have).is_none());                   // the tokens behind the point are gone
    }
    #[test]
    fn one_point_of_each_kind() {
        let mut p = vec![pt(2, Kind::Head), pt(9, Kind::Last)];
        add_point(&mut p, pt(12, Kind::Last));
        assert_eq!(p.iter().map(|p| p.n).collect::<Vec<_>>(), [2, 12]);
    }
    #[test]
    fn least_recently_used_goes_first_and_the_budget_holds() {
        let mut c = cache(300);
        put(&mut c, &[1; 10], vec![pt(8, Kind::Last)], 100);
        put(&mut c, &[2; 10], vec![pt(8, Kind::Last)], 100);
        put(&mut c, &[3; 10], vec![pt(8, Kind::Last)], 100);
        assert!(c.slots.iter().map(Slot::bytes).sum::<usize>() <= 300);
        assert!(c.find(&[1; 12], 0).is_none() && c.find(&[2; 12], 0).is_some() && c.find(&[3; 12], 0).is_some());
        put(&mut c, &[4; 10], vec![pt(8, Kind::Last)], 1000);                   // too big: not kept
        assert!(c.find(&[4; 12], 0).is_none());
    }
    #[test]
    fn an_extension_supersedes_but_a_branch_does_not() {
        let mut c = cache(10_000);
        put(&mut c, &[1, 2, 3, 4], vec![pt(2, Kind::Head), pt(4, Kind::Last)], 10);
        put(&mut c, &[1, 2, 7, 8], vec![pt(2, Kind::Head), pt(4, Kind::Last)], 10);
        assert_eq!(c.slots.len(), 2);
        put(&mut c, &[1, 2, 7, 8, 9, 9], vec![pt(2, Kind::Head), pt(4, Kind::Split), pt(6, Kind::Last)], 10);
        assert_eq!(c.slots.len(), 2);
        assert_eq!(c.find(&[1, 2, 3, 4, 5], 0).unwrap().1, 4);
        assert_eq!(c.find(&[1, 2, 7, 8, 9, 9, 1], 0).unwrap().1, 6);
        assert_eq!(c.find(&[1, 2, 5], 0).unwrap().1, 2);
        assert!(c.find(&[1, 2, 5], 2).is_none());
    }
    #[test]
    fn the_hash_sees_every_byte_and_the_length() {
        let d: Vec<u8> = (0..100u8).collect();
        let h = hash64(5, &d);
        for i in 0..d.len() { let mut e = d.clone(); e[i] ^= 1; assert_ne!(hash64(5, &e), h, "byte {i}"); }
        assert_ne!(hash64(5, &d[..99]), h);
        assert_ne!(hash64(6, &d), h);
    }
}
