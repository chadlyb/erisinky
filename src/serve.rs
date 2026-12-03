//! `inkling serve`: a long-lived engine for a front end (inkserve) that talks to it over stdin and stdout.
//!
//! Up to `lanes` requests run interleaved, each in its own context (INKSERVE_LANES, default 1; always 1 with
//! --kv-disk). Others wait. The protocol is line-based:
//!
//! front end -> engine
//!   `G key=val ... len=N` then N bytes of prompt text, with control tokens written literally (`<|message_user|>`)
//!     With `mark=1` only control tokens right after a 0xFF byte count; the rest is plain text whatever it spells
//!   `X` (or `X ID`) while a request waits or runs: stop it
//! engine -> front end
//!   `R ctx=N vocab=N eos=ID lanes=N` once, when the model is loaded
//!   then, for a request with `id=ID`, every line starts with `@ID `:
//!   `P prompt=N cached=N us=N h=HASH from=live|point|slot|cold wait=US why=-|lane|opening lane=own|empty|taken|new lanes=N` after the
//!     prefill (cached: prompt tokens reused; wait: from arrival to its start, and what for last; lane: the context it got, its own
//!     conversation's, an unused one, another conversation's or a new one; lanes: how many contexts there are now)
//!   `T ID s|n HEX` per generated token (s: control token; HEX: the token's bytes)
//!   `E REASON gen=N think=N us=N paused=US free=PERCENT` at the end. REASON: stop | length | cancel | context | error
//!     (paused: since its start, while others had the GPU; free: the Mac's memory; both only for requests that started)
//!     (error: a GPU command failed or the logits were NaN or infinite; the reply is cut and the engine drops its cached context.
//!     If the GPU then refuses even a trivial command, the engine exits with status 1)
//!   `F MESSAGE` for a malformed request
//!   With n > 1 (several samples of one prompt): `t I ID s|n HEX` per token of sample I (0-based) instead of `T`, and after each
//!   sample `e I REASON gen=N think=N seed=S ent_mean=X ent_tail=X ent_worst=X`; the `E` line comes last, with the totals and the
//!   first sample's reason that is not stop (else stop; cancel and error end the request at once). ent_*: the entropy in nats of the distributions the sample's tokens
//!   were drawn from (softcapped, temperature 1): the mean, the mean over the last 256 tokens, and the highest mean over 256
//!   consecutive tokens (lower: more confident). The samples are decoded side by side from the prompt's state (`gen_rows`;
//!   INKSERVE_MULTI_SEQ=1: one after another), and the context stays at the prompt's end. Without DSpark, sample I is the
//!   reply n=1 gives with seed S, token for token (with DSpark, n=1 decodes speculatively: another random stream).
//!
//! Request keys: id (a word, for requests that overlap), max (new tokens, per sample), temp, top_p, top_k (0 = off), min_p (0 = off: leave out tokens below min_p times the most likely one's probability), seed, budget (thinking tokens; 0 = off), mark (1: see above), n (samples, 1-8; n > 1 needs GPU sampling: no top_k or top_p).
//!
//! Interleaving. Each running request has its own K/V cache, rings and convolution state (`Conv`); changing over swaps the
//! engine's buffers, with the GPU idle. The running requests take turns: a chunk of prefill, or SLICE of decoding. A new one goes
//! first. Nothing a request computes depends on the others, so its tokens are the same as alone (the draws depend on the seed and
//! the position only). A request waits while a running prefill is about to compute an opening they share.
//!
//! Prefix cache. The full-attention K/V only grows, so any prefix of it stays valid. The sliding-window rings and the
//! convolution state are overwritten as the context advances, so going back needs a copy of them: a restore point. A prompt
//! continues from whichever reaches deepest into it:
//!   - a whole live context (of an idle lane), if the prompt extends it (the client sent back exactly what was generated),
//!   - a restore point of a live context, taken two tokens before the end of each prompt (the client re-rendered the reply
//!     differently, e.g. without reasoning), before the first user message, and where a prompt parted from another one,
//!   - a restore point of a parked conversation. One is parked when a request would lose its points (prefix.rs), within
//!     INKSERVE_CACHE_GB of memory (default 4, 0 = off: one conversation, points at prompt ends only),
//!   - a cartridge: with INKSERVE_CACHE_DIR, the state before the first user message is kept on disk across restarts.
//!
//! Thinking budget. After `budget` thinking tokens the engine emits `<|end_message|>` itself, which closes the thinking
//! block, and bans `<|content_thinking|>` for the rest of the reply. The model then writes text or calls a tool.
//!
//! Sampling. Without top-k or top-p (the model's defaults), tokens are drawn on the GPU and the next step is committed
//! before the CPU reads the token (`gen_chained`), so decoding runs at the engine's GPU-chained speed. Otherwise, or with
//! INKSERVE_CPU_SAMPLE=1, the CPU samples between steps (`Pick`). The two draw from the same distribution, with different
//! random streams. INKSERVE_PROF=1 prints the CPU loop's per-token times to stderr.
//!
//! DSpark (DSPARK.md). Started with a drafter (`inkling serve --ref Inkling-2-Mini-dspark.gguf`), the GPU path decodes
//! speculatively instead (`gen_dspark`): the drafter proposes DEPTH tokens, one verify pass checks them, and standard
//! speculative sampling keeps the output distribution exact. INKSERVE_DSPARK_DEPTH sets the maximum depth (default 7).

use crate::engine::{DraftCtx, Drafter, Engine, KvBufs, Rows, SampArgs, EXT, VERIFY_BATCH};
use std::rc::Rc;
use crate::prefix::{add_point, best_point, common, Cache, Kind, Point, State};
use crate::session::Session;
use crate::tokenizer::Tokenizer;
use objc2_metal::MTLCommandBuffer;
use std::collections::{HashMap, HashSet, VecDeque};
use std::io::{BufRead, Read, Write};
use std::sync::mpsc::{Receiver, RecvTimeoutError, TryRecvError};
use std::time::{Duration, Instant};

/// shortest system prompt (with tools) worth a restore point, and shortest shared opening past what is cached, in tokens
const MIN_HEAD: usize = 256;
const MIN_SPLIT: usize = 1024;
/// shortest system prompt worth a cartridge on disk
const MIN_DISK: usize = 1024;
/// a turn, when several requests run: decoding time, or tokens of prefill
const SLICE: Duration = Duration::from_millis(250);
const QUANTUM: usize = 2048;
/// contexts beyond one are parked and freed after this long without a request, or once memory is short
const IDLE: Duration = Duration::from_secs(600);
/// least share of the Mac's memory that a new context must leave free, in percent (kern.memorystatus_level), and the share
/// under which idle contexts go
const FREE_NEW: usize = 25;
const FREE_IDLE: usize = 15;

struct Req { id: String, max: usize, temp: f32, top_p: f32, top_k: usize, min_p: f32, ban_p1: u32, seed: u64, budget: usize, len: usize, mark: bool, n: usize }

fn parse_req(line: &str) -> Result<Req, String> {
    let mut r = Req { id: String::new(), max: 16384, temp: 1.0, top_p: 1.0, top_k: 0, min_p: 0.0, ban_p1: 0, seed: 0, budget: 0, len: usize::MAX, mark: false, n: 1 };
    for kv in line.split_whitespace().skip(1) {
        let (k, v) = kv.split_once('=').ok_or_else(|| format!("bad field {kv}"))?;
        let bad = || format!("bad value {kv}");
        match k {
            "id" => r.id = v.into(),
            "max" => r.max = v.parse().map_err(|_| bad())?,
            "temp" => r.temp = v.parse().map_err(|_| bad())?,
            "top_p" => r.top_p = v.parse().map_err(|_| bad())?,
            "top_k" => r.top_k = v.parse().map_err(|_| bad())?,
            "min_p" => r.min_p = v.parse().map_err(|_| bad())?,
            "seed" => r.seed = v.parse().map_err(|_| bad())?,
            "budget" => r.budget = v.parse().map_err(|_| bad())?,
            "mark" => r.mark = v == "1",
            "len" => r.len = v.parse().map_err(|_| bad())?,
            "n" => r.n = v.parse().map_err(|_| bad())?,
            _ => return Err(format!("unknown field {k}")),
        }
    }
    if r.len == usize::MAX { return Err("missing len".into()); }

    Ok(r)
}

/// Sampling over the whole vocabulary: softcap -> temperature -> top-k -> top-p -> draw. Temperature 0 is argmax.
struct Pick { state: u64 }

impl Pick {
    fn next_f32(&mut self) -> f32 {
        // splitmix64, as in sampler.rs
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (z >> 40) as f32 / (1u64 << 24) as f32
    }

    fn pick(&mut self, lg: &[f32], softcap: f32, r: &Req, ban: Option<u32>) -> u32 {
        let mut best = if ban == Some(0) { 1 } else { 0 };
        for (i, &x) in lg.iter().enumerate() {
            if Some(i as u32) != ban && x > lg[best] { best = i; }
        }
        if r.temp <= 0.0 { return best as u32; }
        let f = |x: f32| (if softcap > 0.0 { softcap * (x / softcap).tanh() } else { x }) / r.temp;
        let m = f(lg[best]);
        // tokens more than 30 nats below the best carry < e^-30 each; leaving them out changes nothing measurable.
        // The softcap is monotonic, so the cut maps back to a raw-logit threshold; the cheap test on the raw logit runs
        // first (with a margin), and only its survivors pay for tanh and the exact test, which picks the same set.
        let y = r.temp * (m - 30.0);
        let raw_cut = if softcap <= 0.0 { y } else if y <= -softcap { f32::NEG_INFINITY } else { softcap * (y / softcap).atanh() };
        let raw_cut = raw_cut - 1e-3 * raw_cut.abs() - 1e-3;
        let mut cand: Vec<(f32, u32)> = lg.iter().enumerate()
            .filter(|&(i, &x)| x > raw_cut && Some(i as u32) != ban && i as u32 + 1 != r.ban_p1)
            .filter_map(|(i, &x)| { let s = f(x) - m; if s > -30.0 && (r.min_p <= 0.0 || s >= r.min_p.ln()) { Some((s, i as u32)) } else { None } })
            .collect();
        cand.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
        if r.top_k > 0 { cand.truncate(r.top_k); }
        let p: Vec<f32> = cand.iter().map(|c| c.0.exp()).collect();
        let sum: f32 = p.iter().sum();
        let mut n = p.len();
        if r.top_p < 1.0 {
            let mut cum = 0.0;
            for (i, &v) in p.iter().enumerate() { cum += v / sum; if cum >= r.top_p { n = i + 1; break; } }
        }
        let total: f32 = p[..n].iter().sum();
        let mut x = self.next_f32() * total;
        for i in 0..n { x -= p[i]; if x <= 0.0 { return cand[i].1; } }
        cand[n - 1].1
    }
}

/// the most samples one request may ask for
const MAX_N: usize = 8;

/// the seed of sample i of a request with seed `seed` (sample 0 keeps it)
fn sample_seed(seed: u64, i: usize) -> u64 {
    if i == 0 { return seed; }
    let mut z = seed.wrapping_add((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// several samples of one prompt (n > 1): where they start from, and how far they got
struct Multi {
    i: usize,                    // the sample running
    seed: u64,                   // the request's
    p: usize,                    // the prompt's length: every sample starts here
    state: State,                // the prompt's conv state and rings
    logits: Vec<f32>,            // the prompt's last logits
    ents: Vec<f32>,              // the running sample's entropies
    gen: usize, think: usize,    // totals of the finished samples
    reason: Option<&'static str>,
}

/// one sample of a request decoded in rows (gen_rows)
struct RowState { seed: u64, alive: bool, gen: usize, think_n: usize, thinking: bool, ents: Vec<f32>, reason: &'static str }

/// gen_rows' progress: the samples, the next position to stream, and the rows while the request is paused
struct RowsJob { rows: Vec<RowState>, q: usize, started: bool, parked: Option<Rows> }

/// (mean, mean of the last 256, highest mean over 256 consecutive) of a sample's entropies
fn ent_stats(e: &[f32]) -> (f64, f64, f64) {
    if e.is_empty() { return (f64::NAN, f64::NAN, f64::NAN); }
    let w = e.len().min(256);
    let mean = |v: &[f32]| v.iter().map(|&x| x as f64).sum::<f64>() / v.len() as f64;
    let mut s: f64 = e[..w].iter().map(|&x| x as f64).sum();
    let mut worst = s;
    for i in w..e.len() { s += e[i] as f64 - e[i - w] as f64; worst = worst.max(s); }
    (mean(e), mean(&e[e.len() - w..]), worst / w as f64)
}

fn special_id(tk: &Tokenizer, n_vocab: usize, name: &str) -> u32 {
    (0..n_vocab as u32).find(|&i| tk.is_special(i) && tk.decode_bytes(i) == name.as_bytes())
        .unwrap_or_else(|| panic!("control token {name} not in the vocabulary"))
}

/// Run `toks` through the model after the session's context; the logits of the last one stay in the engine.
/// A single token goes through a decode step, which is cheaper than a one-token prefill. (At erisinky 3890bd5 a
/// one-token prefill also gave wrong logits; upstream pull request #2, merged here, fixes that.)
fn feed(eng: &Engine, sess: &mut Session, toks: &[u32]) {
    if toks.len() > 1 { sess.prefill(toks); return; }
    let pos = sess.n_past;
    eng.set_tokens(pos, toks);
    eng.gen_reserve(pos);
    eng.step(pos, true, false).waitUntilCompleted();
    sess.n_past += 1;
}

/// Generation with sampling on the GPU and one step in flight. While the GPU runs the step that consumes token q (and
/// draws token q + 1), the CPU streams token q and commits the next step, so the GPU never waits for the CPU. The draw is
/// exact (Gumbel-max over the whole vocabulary, softcap and temperature applied), and the thinking budget runs on the GPU
/// too (k_sampstate); the CPU mirrors it for the counts. The step for the stop token runs as well: the template writes
/// that token after every assistant message, so the state it leaves is the next prompt's, and `live` gets the token.
/// Returns the end reason, or None if `yields` asked for a pause: the state is complete up to `live`, and the next call goes on.
fn gen_chained(eng: &Engine, c: &mut Conv, j: &mut Job, tk: &Tokenizer, think: u32, end: u32, out: &mut impl Write,
               stop: &mut dyn FnMut() -> bool, yields: &mut dyn FnMut() -> bool) -> Option<&'static str> {
    let r = &j.r;
    let sample = j.multi.as_ref().map(|m| m.i);
    eng.ent_on.set(sample.is_some());
    let state = eng.max_ctx;                     // spare token slots past the context hold the sampler's state
    let (saved, resumed) = j.chain.map_or(([0u32; 4], false), |s| (s, true));
    eng.set_tokens(state, &saved[..3]);
    eng.samp.set(Some(SampArgs { n: eng.n_vocab as u32, seed_lo: r.seed as u32, seed_hi: (r.seed >> 32) as u32, think, end,
                                 budget: r.budget as u32, state: state as u32, temp: r.temp, softcap: eng.softcap, min_p: r.min_p, ban_p1: r.ban_p1, ..Default::default() }));
    let allowed = |gen: usize, q: usize| gen < r.max && q + 2 < eng.max_ctx;
    // commit the step that consumes toks[q]; growing the cache needs an idle GPU, so wait for `prev` first if it must grow
    let commit = |q: usize, prev: Option<&crate::metal::CmdBuf>| {
        if q >= eng.kv_capacity() { if let Some(p) = prev { p.waitUntilCompleted(); } eng.gen_reserve(q); }
        eng.step(q, true, true)
    };
    let mut q = c.sess.n_past;                   // position of the next token to stream
    let mut ready = if resumed { eng.set_tokens(q, &saved[3..]); None } else {
        let first = eng.gpu.cmd();
        eng.encode_sample(&first, q - 1);
        first.commit();
        Some(first)                              // completes once toks[q] is final
    };
    let mut consuming = if allowed(j.gen, q) { Some(commit(q, ready.as_ref())) } else { None };
    let reason = loop {
        if !allowed(j.gen, q) { break Some("length"); }
        if let Some(cb) = &ready { cb.waitUntilCompleted(); }
        let tok = eng.token_at(q);
        let step = consuming.take().expect("the step for an allowed token is committed");
        if eng.bad_logits() { ready = Some(step); break Some("error"); }
        c.sess.n_past = q + 1;
        c.live.push(tok);
        if let Some(m) = &mut j.multi { m.ents.push(eng.entropy_at(q)); }
        if tok == tk.eos { ready = Some(step); break Some("stop"); }
        let kind = if tk.is_special(tok) { 's' } else { 'n' };
        match sample {
            Some(i) => writeln!(out, "{}t {i} {tok} {kind} {}", j.tag, hex(&tk.decode_bytes(tok))).unwrap(),
            None => writeln!(out, "{}T {tok} {kind} {}", j.tag, hex(&tk.decode_bytes(tok))).unwrap(),
        }
        out.flush().unwrap();
        j.gen += 1;
        if tok == think { j.thinking = true; } else if tok == end { j.thinking = false; } else if j.thinking { j.think_n += 1; }
        if stop() { ready = Some(step); break Some("cancel"); }
        q += 1;
        if allowed(j.gen, q) {
            if yields() {
                step.waitUntilCompleted();       // it drew toks[q]
                if eng.bad_logits() { ready = Some(step); break Some("error"); }
                j.chain = Some([eng.token_at(state), eng.token_at(state + 1), eng.token_at(state + 2), eng.token_at(q)]);
                ready = None;
                break None;
            }
            consuming = Some(commit(q, Some(&step)));
        }
        ready = Some(step);
    };
    if let Some(cb) = &ready { cb.waitUntilCompleted(); }
    eng.samp.set(None);
    eng.ent_on.set(false);
    reason
}

/// n > 1: the samples decoded side by side, one engine row each (engine/rows.rs), with one step of all live rows in flight
/// as in `gen_chained`. A row whose sample ends drops out of the next steps. The rows start as copies of the prompt's state,
/// which they never write: the context stays at the prompt's end (`live` is the prompt), whatever the samples were.
/// Row i draws with sample_seed(seed, i), so sample i is the n = 1 reply with that seed, token for token.
fn gen_rows(eng: &Engine, c: &mut Conv, j: &mut Job, tk: &Tokenizer, think: u32, end: u32, out: &mut impl Write,
            stop: &mut dyn FnMut() -> bool, yields: &mut dyn FnMut() -> bool) -> Option<&'static str> {
    let r = &j.r;
    let state = eng.max_ctx;
    let p = c.sess.n_past;
    let rj = j.rows.get_or_insert_with(|| {
        eng.reserve((p + r.max + 2).min(eng.max_ctx), false);
        RowsJob { rows: (0..r.n).map(|i| RowState { seed: sample_seed(r.seed, i), alive: true, gen: 0, think_n: 0, thinking: false, ents: Vec::new(), reason: "stop" }).collect(),
                  q: p, started: false, parked: None }
    });
    match rj.parked.take() { Some(x) => eng.rows_put(x), None => if !rj.started { eng.rows_begin(r.n); } }
    eng.ent_on.set(true);
    let args = |seed: u64| SampArgs { n: eng.n_vocab as u32, seed_lo: seed as u32, seed_hi: (seed >> 32) as u32, think, end, budget: r.budget as u32,
                                      state: state as u32, temp: r.temp, softcap: eng.softcap, min_p: r.min_p, ban_p1: r.ban_p1, ..Default::default() };
    let allowed = |gen: usize, q: usize| gen < r.max && q + 2 < eng.max_ctx;
    let live = |rows: &[RowState], q: usize| -> Vec<(usize, SampArgs)> {
        rows.iter().enumerate().filter(|(_, x)| x.alive && allowed(x.gen, q)).map(|(i, x)| (i, args(x.seed))).collect()
    };
    let commit = |q: usize, rows: &[(usize, SampArgs)]| { let cb = eng.gpu.cmd(); eng.encode_step_rows(&cb, q, rows); cb.commit(); cb };
    let mut q = rj.q;
    let mut ready = None;
    if !rj.started {
        rj.started = true;
        for i in 0..r.n { eng.row_set_tokens(i, state, &[0, 0, 0]); }    // a fresh sampler state, as gen_chained's
        let first = eng.gpu.cmd();
        eng.encode_sample_rows(&first, q - 1, &live(&rj.rows, q));
        first.commit();
        ready = Some(first);
    }
    let mut stepping = live(&rj.rows, q);
    let mut consuming = if stepping.is_empty() { None } else { Some(commit(q, &stepping)) };
    let reason = loop {
        if let Some(cb) = &ready { cb.waitUntilCompleted(); }
        let Some(step) = consuming.take() else { break Some("stop") };
        let mut cancelled = false;
        for &(i, _) in &stepping {
            let x = &mut rj.rows[i];
            if eng.row_bad_logits(i) { x.alive = false; x.reason = "error"; continue; }
            let tok = eng.row_token_at(i, q);
            x.ents.push(eng.row_entropy_at(i, q));
            if tok == tk.eos { x.alive = false; x.reason = "stop"; continue; }
            writeln!(out, "{}t {i} {tok} {} {}", j.tag, if tk.is_special(tok) { 's' } else { 'n' }, hex(&tk.decode_bytes(tok))).unwrap();
            x.gen += 1;
            if tok == think { x.thinking = true; } else if tok == end { x.thinking = false; } else if x.thinking { x.think_n += 1; }
            if !allowed(x.gen, q + 1) { x.alive = false; x.reason = "length"; }
        }
        out.flush().unwrap();
        // the e line of every row that just ended
        for &(i, _) in &stepping {
            let x = &rj.rows[i];
            if !x.alive {
                let (mean, tail, worst) = ent_stats(&x.ents);
                writeln!(out, "{}e {i} {} gen={} think={} seed={} ent_mean={mean:.4} ent_tail={tail:.4} ent_worst={worst:.4}", j.tag, x.reason, x.gen, x.think_n, x.seed).unwrap();
            }
        }
        out.flush().unwrap();
        if stop() { cancelled = true; }
        q += 1;
        stepping = live(&rj.rows, q);
        if cancelled { ready = Some(step); break Some("cancel"); }
        if stepping.is_empty() { ready = Some(step); break Some("done"); }
        if yields() {
            step.waitUntilCompleted();
            rj.q = q;
            rj.parked = eng.rows_take();
            eng.ent_on.set(false);
            return None;
        }
        consuming = Some(commit(q, &stepping));
        ready = Some(step);
    };
    if let Some(cb) = &ready { cb.waitUntilCompleted(); }
    eng.ent_on.set(false);
    if reason == Some("cancel") {
        for (i, x) in rj.rows.iter_mut().enumerate().filter(|(_, x)| x.alive) {
            x.alive = false; x.reason = "cancel";
            let (mean, tail, worst) = ent_stats(&x.ents);
            writeln!(out, "{}e {i} cancel gen={} think={} seed={} ent_mean={mean:.4} ent_tail={tail:.4} ent_worst={worst:.4}", j.tag, x.gen, x.think_n, x.seed).unwrap();
        }
        out.flush().unwrap();
    }
    eng.rows_end();
    j.gen = rj.rows.iter().map(|x| x.gen).sum();
    j.think_n = rj.rows.iter().map(|x| x.think_n).sum();
    if reason == Some("cancel") { return Some("cancel"); }
    if let Some(x) = rj.rows.iter().find(|x| x.reason == "error") { return Some(x.reason); }
    Some(rj.rows.iter().map(|x| x.reason).find(|&w| w != "stop").unwrap_or("stop"))
}

/// DSpark generation: speculative cycles on the GPU (DSPARK.md). Each cycle drafts `depth` tokens after the anchor (the
/// last token streamed, not yet fed through the model), runs one verify pass over anchor + drafts, and keeps the
/// accepted drafts plus the target's next token, which becomes the new anchor. The CPU walks the kept tokens in order and
/// applies what the GPU sampler state does in plain decoding: the thinking budget (forcing `end`, then banning `think`),
/// eos, the token limit. A token it changes or stops at cuts the cycle there, and `verify_rollback` drops the rest.
///
/// Depth and fall-back. A cycle pays off only if it keeps more tokens than plain steps would make in the same time.
/// The loop keeps a running acceptance of draft j given that drafts before it were accepted. Each cycle takes the depth
/// with the most expected tokens per unit of cost: 1 + the sum over j <= depth of the product of acceptances, divided by
/// the cycle's cost in plain steps (`COST`, from prof_verify at ~2.4K context). The costs are fixed, not timed, so the
/// choices depend only on the tokens, and a seed always gives the same reply. When after 8 cycles no depth beats a plain
/// step, it runs a stretch of plain steps (one in flight, as `gen_chained`): 32 tokens, doubling up to 128 while DSpark
/// keeps losing. Generation starts with 16 plain steps. INKSERVE_DSPARK_ALWAYS=1 runs every cycle at the full depth,
/// with no fall-back.
///
/// The last anchor goes through one decode step at the end, so the state matches plain decoding's (which also feeds the
/// stop token). The draws differ from `gen_chained`'s (another random stream), with the same distribution.
/// Where gen_dspark paused: the last token streamed (not yet fed), the sampler's state and what it has learned.
struct Spec { anchor: u32, thinking: bool, ban: bool, acc_p: [f64; 7], seen: [usize; 7], use_ds: bool, stretch: usize, n_ds: usize, left: usize }

#[allow(clippy::too_many_arguments)]
fn gen_dspark(eng: &Engine, d: &Drafter, x: &DraftCtx, max_depth: usize, sess: &mut Session, live: &mut Vec<u32>, r: &Req, tk: &Tokenizer,
              think: u32, end: u32, stop: &mut dyn FnMut() -> bool, yields: &mut dyn FnMut() -> bool,
              saved: &mut Option<Spec>, out: &mut impl Write, tag: &str, gen: &mut usize, think_n: &mut usize) -> Option<&'static str> {
    if r.max == 0 { return Some("length"); }
    let state = eng.max_ctx;                     // the sampler state slots: [thinking, thinking tokens, think banned]
    let old = saved.take();
    eng.set_tokens(state, &old.as_ref().map_or([0, 0, 0], |o| [o.thinking as u32, *think_n as u32, o.ban as u32]));
    let sa = SampArgs { n: eng.n_vocab as u32, seed_lo: r.seed as u32, seed_hi: (r.seed >> 32) as u32, think, end,
                        budget: r.budget as u32, state: state as u32, temp: r.temp, softcap: eng.softcap, min_p: r.min_p, ban_p1: r.ban_p1, ..Default::default() };
    let samp = (r.temp > 0.0).then_some(sa);     // None: greedy drafts and verify
    let mut q = sess.n_past;                     // the anchor's position
    let (t0, prof) = (Instant::now(), std::env::var("INKSERVE_PROF").is_ok());
    let always = std::env::var("INKSERVE_DSPARK_ALWAYS").is_ok();
    eng.draft_local.set(0);                      // every new token also enters the windows
    match &old {
        Some(o) => eng.set_tokens(q, &[o.anchor]),
        None => {
            // the first token
            eng.samp.set(Some(sa));
            let cb = eng.gpu.cmd();
            eng.encode_sample(&cb, q - 1);
            cb.commit();
            cb.waitUntilCompleted();
            eng.samp.set(None);
        }
    }
    let (mut thinking, mut ban) = old.as_ref().map_or((false, false), |o| (o.thinking, o.ban));
    let t_setup = t0.elapsed().as_secs_f64();
    // stream one token; Some(reason) if generation stops with it as the last
    let mut emit = |tok: u32, pos: usize, gen: &mut usize, think_n: &mut usize, thinking: &mut bool| -> Option<&'static str> {
        live.push(tok);
        if tok == tk.eos { return Some("stop"); }
        writeln!(out, "{tag}T {tok} {} {}", if tk.is_special(tok) { 's' } else { 'n' }, hex(&tk.decode_bytes(tok))).unwrap();
        out.flush().unwrap();
        *gen += 1;
        if tok == think { *thinking = true; } else if tok == end { *thinking = false; } else if *thinking { *think_n += 1; }
        if *gen >= r.max || pos + 3 >= eng.max_ctx { return Some("length"); }
        None
    };
    let mut reason = if eng.bad_logits() { Some("error") } else if old.is_some() { None } else { emit(eng.token_at(q), q, gen, think_n, &mut thinking) };
    let mut inflight: Option<crate::metal::CmdBuf> = None;     // a plain step that already fed the anchor
    // the fall-back's measurements: plain step ms, and averages of tokens and ms per cycle
    let (mut use_ds, mut stretch, mut n_ds) = old.as_ref().map_or((always, 16usize, 0usize), |o| (o.use_ds, o.stretch, o.n_ds));
    // cycle ms over plain step ms by depth (prof_verify at 2.4K context plus the draft), until measured
    // cycle cost in plain steps by depth: verify pass + draft over a decode step (prof_verify at ~2.4K context)
    const COST: [f64; 8] = [1.0, 1.64, 1.88, 2.22, 2.6, 3.0, 3.4, 3.8];
    let (mut step_ms, cost) = (0f64, COST);
    let (mut acc_p, mut seen) = old.as_ref().map_or(([0.7f64, 0.6, 0.55, 0.55, 0.55, 0.55, 0.55], [0usize; 7]), |o| (o.acc_p, o.seen));
    // expected tokens per plain step of a cycle at depth dd
    let rate = |dd: usize, acc_p: &[f64; 7], cost: &[f64; 8]| {
        let (mut e, mut pr) = (1.0, 1.0);
        for a in &acc_p[..dd] { pr *= a; e += pr; }
        e / cost[dd]
    };
    let mut by_depth = [0usize; 8];
    let (mut cycles, mut ds_toks, mut t_gpu, mut plain_toks) = (0usize, 0usize, 0f64, 0usize);
    let mut paused = false;
    // what is left of a stretch that was paused: pausing changes nothing that a seed decides
    let mut left = old.as_ref().map_or(0, |o| o.left);
    while reason.is_none() && !paused {
        if !use_ds {
            // a stretch of plain steps, one in flight: the step for position i feeds token i and draws token i + 1
            eng.samp.set(Some(sa));
            let (tp, q_in) = (Instant::now(), q);
            let len = if left > 0 { std::mem::take(&mut left) } else { stretch };
            if q >= eng.kv_capacity() { eng.gen_reserve(q); }
            let mut cur = eng.step(q, true, true);
            loop {
                let more = !paused && q + 1 - q_in < len && q + 4 < eng.max_ctx;
                let next = more.then(|| {
                    if q + 1 >= eng.kv_capacity() { cur.waitUntilCompleted(); eng.gen_reserve(q + 1); }
                    eng.step(q + 1, true, true)
                });
                cur.waitUntilCompleted();
                q += 1;
                reason = if eng.bad_logits() { Some("error") } else { emit(eng.token_at(q), q, gen, think_n, &mut thinking) };
                if reason.is_none() && stop() { reason = Some("cancel"); }
                paused |= reason.is_none() && yields();      // the step in flight is the last
                match next {
                    Some(nx) if reason.is_some() => { inflight = Some(nx); break; }
                    Some(nx) => cur = nx,
                    None => break,
                }
            }
            eng.samp.set(None);
            // the GPU sampler state ran these tokens (its forced end and ban included)
            thinking = eng.token_at(state) != 0;
            ban = eng.token_at(state + 2) != 0;
            plain_toks += q - q_in;
            step_ms = tp.elapsed().as_secs_f64() * 1e3 / (q - q_in) as f64;
            sess.n_past = q;
            if paused && q - q_in < len { left = len - (q - q_in); continue; }
            (use_ds, n_ds) = (true, 0);
            x.reserve(eng, q + 16);
            continue;
        }
        let depth = if always { max_depth } else {
            (1..=max_depth).max_by(|&a, &b| rate(a, &acc_p, &cost).total_cmp(&rate(b, &acc_p, &cost))).unwrap()
        };
        if q + depth + 3 >= eng.max_ctx { reason = Some("length"); break; }
        if q + depth >= eng.kv_capacity() { eng.gen_reserve(q + depth); }
        x.reserve(eng, q + 16);
        let rows = eng.swa_save(q, depth + 1);
        let cb = eng.gpu.cmd();
        let from = x.n.get().min(q);
        eng.encode_draft_commit(d, x, &cb, from, q - from);
        eng.encode_draft(d, x, &cb, q, depth, samp);
        eng.encode_verify(&cb, q, depth + 1);
        match samp { Some(sa) => eng.encode_verify_spec(&cb, q, depth, sa), None => eng.encode_verify_sample(&cb, q, depth + 1, None) }
        cb.commit();
        cb.waitUntilCompleted();
        t_gpu += (cb.GPUEndTime() - cb.GPUStartTime()) * 1e3;
        if eng.bad_logits() { reason = Some("error"); break; }
        let tgt: Vec<u32> = (0..=depth).map(|i| eng.verify_token(i)).collect();
        let mut acc = 0;
        while acc < depth && eng.token_at(q + 1 + acc) == tgt[acc] { acc += 1; }
        // walk the kept tokens; k = how many positions past the anchor stay
        let mut k = 0;
        while k <= acc {
            let mut tok = tgt[k];
            let forced = thinking && r.budget > 0 && *think_n >= r.budget;
            if forced { tok = end; ban = true; }
            k += 1;
            reason = emit(tok, q + k, gen, think_n, &mut thinking);
            eng.set_tokens(q + k, &[tok]);
            if forced || reason.is_some() { break; }
        }
        eng.verify_rollback(&rows, q, depth + 1, k);
        q += k;
        sess.n_past = q;
        eng.set_tokens(state, &[thinking as u32, *think_n as u32, ban as u32]);
        if reason.is_none() && stop() { reason = Some("cancel"); }
        // draft j was seen if all before it were accepted
        for j in 0..(acc + 1).min(depth) { acc_p[j] += 0.1 * ((j < acc) as u32 as f64 - acc_p[j]); seen[j] += 1; }
        // a depth hardly tried yet is expected to keep what the one before it keeps
        for j in 1..7 { if seen[j] < 4 { acc_p[j] = acc_p[j - 1]; } }
        paused = reason.is_none() && yields();
        by_depth[depth] += 1;
        (n_ds, cycles, ds_toks) = (n_ds + 1, cycles + 1, ds_toks + k);
        if !always && n_ds > 8 && (1..=max_depth).all(|dd| rate(dd, &acc_p, &cost) < 1.0) {
            stretch = if stretch < 32 { 32 } else { (stretch * 2).min(128) };
            use_ds = false;
        } else if n_ds == 33 {
            stretch = 16;                        // DSpark is winning: the next loss starts with a short stretch again
        }
    }
    if reason.is_none() {
        // another request's turn. A step in flight can't be: the stretch that pauses launches none
        *saved = Some(Spec { anchor: eng.token_at(q), thinking, ban, acc_p, seen, use_ds, stretch, n_ds, left });
        sess.n_past = q;
        return None;
    }
    // feed the last anchor (the stop token included, as gen_chained does), unless a plain step already did
    match inflight {
        Some(cb) => cb.waitUntilCompleted(),
        None => {
            if q >= eng.kv_capacity() { eng.gen_reserve(q); }
            eng.step(q, true, false).waitUntilCompleted();
        }
    }
    sess.n_past = q + 1;
    if prof {
        let c = cycles.max(1) as f64;
        eprintln!("[dspark prof] ctx={q} setup {:.1} ms; {cycles} cycles, {:.2} tokens per cycle, GPU {:.2} ms per cycle; {plain_toks} plain tokens \
                   ({step_ms:.2} ms each, last stretch); {:.1} ms in all; cycles by depth {:?}", t_setup * 1e3, ds_toks as f64 / c, t_gpu / c, t0.elapsed().as_secs_f64() * 1e3, &by_depth[1..=max_depth]);
    }
    reason
}

fn hex(b: &[u8]) -> String { b.iter().map(|x| format!("{x:02x}")).collect() }

/// what the front end sent
enum Msg { Request(Req, Vec<u8>), Bad(String, String), Stop(String) }

/// Requests and stops, read by a thread so that a running one can look for them without blocking.
struct Inbox {
    rx: Receiver<Msg>,
    new: VecDeque<(Req, Vec<u8>)>,
    bad: Vec<(String, String)>,
    ids: HashMap<String, usize>,     // requests accepted and not finished
    stops: HashSet<String>,
    eof: bool,
}

impl Inbox {
    fn open() -> Inbox {
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let mut input = std::io::stdin().lock();
            loop {
                let mut line = String::new();
                if input.read_line(&mut line).unwrap_or(0) == 0 { return; }      // front end gone: the channel closes
                let line = line.trim_end();
                let id = |k: &str| line.split_whitespace().find_map(|f| f.strip_prefix(k)).unwrap_or("").to_string();
                let m = if line.is_empty() { continue } else if line == "X" || line.starts_with("X ") { Msg::Stop(line[1..].trim().into()) } else {
                    match parse_req(line) {
                        Ok(r) => {
                            let mut body = vec![0u8; r.len];
                            if input.read_exact(&mut body).is_err() { return; }
                            Msg::Request(r, body)
                        }
                        Err(e) => Msg::Bad(id("id="), e),
                    }
                };
                if tx.send(m).is_err() { return; }
            }
        });
        Inbox { rx, new: VecDeque::new(), bad: Vec::new(), ids: HashMap::new(), stops: HashSet::new(), eof: false }
    }
    fn take(&mut self, m: Msg) {
        match m {
            Msg::Request(r, b) => {
                let n = self.ids.entry(r.id.clone()).or_insert(0);
                if *n > 0 && !r.id.is_empty() { self.bad.push((r.id.clone(), "this id is in use".into())); return; }
                *n += 1;
                self.new.push_back((r, b));
            }
            Msg::Bad(id, e) => self.bad.push((id, e)),
            Msg::Stop(id) => if self.ids.contains_key(&id) { self.stops.insert(id); }      // else it arrived after the reply ended
        }
    }
    fn poll(&mut self) {
        loop {
            match self.rx.try_recv() {
                Ok(m) => self.take(m),
                Err(TryRecvError::Empty) => return,
                Err(TryRecvError::Disconnected) => { self.eof = true; return; }
            }
        }
    }
    /// Wait for something. False: `d` passed without.
    fn wait(&mut self, d: Option<Duration>) -> bool {
        let m = match d { Some(d) => self.rx.recv_timeout(d), None => self.rx.recv().map_err(|_| RecvTimeoutError::Disconnected) };
        match m {
            Ok(m) => self.take(m),
            Err(RecvTimeoutError::Timeout) => return false,
            Err(RecvTimeoutError::Disconnected) => self.eof = true,
        }
        true
    }
    /// True if the front end stopped this request or is gone.
    fn cancelled(&mut self, id: &str) -> bool { self.poll(); self.eof || self.stops.contains(id) }
    fn finished(&mut self, id: &str) {
        if let Some(n) = self.ids.get_mut(id) { *n -= 1; if *n == 0 { self.ids.remove(id); } }
        self.stops.remove(id);
    }
}

/// a context: what the engine holds while it is the active one, and its buffers (`kv`) while it is not
struct Conv<'a> {
    kv: Option<KvBufs>,
    sess: Session<'a>,
    live: Vec<u32>,         // tokens whose state it holds, in order
    points: Vec<Point>,     // where `live` can be resumed
    draft: Option<Rc<DraftCtx>>,     // DSpark: what the drafter has seen of it
    busy: bool,
    used: u64,
}

impl Conv<'_> {
    /// how much of `toks` it can continue from, and whether that is all of it (not only up to a point)
    fn reach(&self, toks: &[u32]) -> (usize, bool) {
        if !self.live.is_empty() && toks.len() > self.live.len() && toks.starts_with(&self.live) { return (self.live.len(), true); }
        (best_point(&self.points, &self.live, toks).map_or(0, |p| p.n), false)
    }
}

/// a request that waits for a lane, or for an opening that another one is prefilling
struct Waiting { r: Req, toks: Vec<u32>, since: Instant, why: &'static str }

/// a running request
struct Job {
    r: Req,
    tag: String,
    conv: usize,
    toks: Vec<u32>,
    cached: usize,
    from: &'static str,
    waited: String,                          // the P line's report on its start
    begun: Instant,
    at: usize,                               // prefilled up to here
    cuts: VecDeque<(usize, Kind)>,           // restore points to take on the way
    new_head: Option<Point>,
    started: bool,                           // generation began
    chain: Option<[u32; 4]>,                 // gen_chained's pause: the sampler's state and the next token
    spec: Option<Spec>,                      // gen_dspark's pause
    logits: Option<Vec<f32>>,                // the CPU loop's pause: the logits to sample from
    multi: Option<Multi>,                    // n > 1, INKSERVE_MULTI_SEQ=1: the samples' common start and progress
    rows: Option<RowsJob>,                   // n > 1: gen_rows' progress
    pick: Pick,
    gen: usize, think_n: usize, thinking: bool, budget_hit: bool,
    t_prefill: Duration, t_gen: Duration,    // in its own turns
    t_pick: f64, t_feed: f64,
}

struct Serve<'a, W: Write> {
    eng: &'a Engine,
    tk: &'a Tokenizer,
    dspark: Option<Rc<Drafter>>,
    depth: usize,
    user: u32, think: u32, end: u32, eot: u32,
    cache: Cache,
    convs: Vec<Conv<'a>>,
    active: usize,
    lanes: usize,
    clock: u64,
    inbox: Inbox,
    waiting: VecDeque<Waiting>,
    jobs: VecDeque<Job>,                     // the next to run first
    slice: Duration,
    idle: Duration,
    nosplit: bool, gpu_path: bool, prof: bool,
    multi_seq: bool,                         // INKSERVE_MULTI_SEQ=1: n > 1 one sample after another (the reference for gen_rows)
    out: W,
}

pub fn run(model: &str, ctx: usize, drafter: &str) {
    let eng = Engine::load(model, ctx);
    let dspark = (!drafter.is_empty()).then(|| Rc::new(Drafter::load(&eng.gpu, drafter)));
    let env = |k: &str| std::env::var(k).ok().and_then(|v| v.parse::<usize>().ok());
    let draft = dspark.as_ref().map(|d| {
        eng.taps_begin();
        let c = Rc::new(DraftCtx::new(&eng));
        eng.draft_reset(&c, 0);
        *eng.draft.borrow_mut() = Some((d.clone(), c.clone()));
        c
    });
    let tk = Tokenizer::load(&eng.g);
    // The rings reach their full size (one window per slot) now, so a snapshot always has the live layout.
    eng.reserve(EXT.min(ctx - 1), false);
    let cache = Cache::from_env(&eng, model);
    // the disk tier belongs to one context
    let lanes = if eng.has_tier() { 1 } else { env("INKSERVE_LANES").unwrap_or(1).clamp(1, 16) };
    let mut s = Serve {
        eng: &eng, tk: &tk, dspark, depth: env("INKSERVE_DSPARK_DEPTH").unwrap_or(7).clamp(1, 7),
        user: special_id(&tk, eng.n_vocab, "<|message_user|>"), think: special_id(&tk, eng.n_vocab, "<|content_thinking|>"),
        end: special_id(&tk, eng.n_vocab, "<|end_message|>"), eot: special_id(&tk, eng.n_vocab, "<|endoftext|>"), cache,
        convs: vec![Conv { kv: None, sess: Session::new(&eng, &tk), live: Vec::new(), points: Vec::new(), draft, busy: false, used: 0 }],
        active: 0, lanes, clock: 0, inbox: Inbox::open(), waiting: VecDeque::new(), jobs: VecDeque::new(),
        slice: env("INKSERVE_SLICE_MS").map_or(SLICE, |ms| Duration::from_millis(ms as u64)),      // test hook: 0 changes over after every token
        idle: env("INKSERVE_IDLE_S").map_or(IDLE, |s| Duration::from_secs(s as u64)),       // test hook
        nosplit: std::env::var("INKSERVE_DEBUG").as_deref() == Ok("nosplit"),
        // the GPU path covers the default sampling (no top-k / top-p); INKSERVE_CPU_SAMPLE=1 forces the CPU loop
        gpu_path: !eng.tier_on() && std::env::var("INKSERVE_CPU_SAMPLE").is_err(),
        prof: std::env::var("INKSERVE_PROF").is_ok(), multi_seq: std::env::var("INKSERVE_MULTI_SEQ").is_ok(), out: std::io::stdout().lock(),
    };
    s.line("", &format!("R ctx={} vocab={} eos={} lanes={lanes}", eng.max_ctx, eng.n_vocab, tk.eos));
    s.serve();
}

impl<'a, W: Write> Serve<'a, W> {
    fn line(&mut self, tag: &str, l: &str) { writeln!(self.out, "{tag}{l}").unwrap(); self.out.flush().unwrap(); }

    fn serve(&mut self) {
        let mut quiet = Instant::now();      // since when there was nothing to do
        loop {
            self.inbox.poll();
            for (id, e) in std::mem::take(&mut self.inbox.bad) { self.line(&tag(&id), &format!("F {e}")); }
            while let Some((r, body)) = self.inbox.new.pop_front() { self.receive(r, &body); }
            let mut i = 0;
            while i < self.waiting.len() {
                let w = &self.waiting[i];
                if self.inbox.cancelled(&w.r.id) {
                    let w = self.waiting.remove(i).unwrap();
                    self.line(&tag(&w.r.id), "E cancel gen=0 think=0 us=0");
                    self.inbox.finished(&w.r.id);
                } else {
                    match self.admissible(i) {
                        Ok(conv) => {
                            let w = self.waiting.remove(i).unwrap();
                            self.admit(w, conv);
                        }
                        Err(why) => { self.waiting[i].why = why; i += 1; }
                    }
                }
            }
            if let Some(mut j) = self.jobs.pop_front() {
                match self.turn(&mut j) {
                    Some(reason) => self.finish(j, reason),
                    None => self.jobs.push_back(j),
                }
            } else if self.inbox.eof {
                self.cache.flush();
                return;
            } else if self.convs.len() > 1 {
                // look at memory now and then
                if self.inbox.wait(Some(Duration::from_secs(5))) { quiet = Instant::now(); }
                else if quiet.elapsed() >= self.idle || memory().0 < FREE_IDLE { self.trim(); }
                continue;
            } else { self.inbox.wait(None); }
            quiet = Instant::now();
        }
    }

    /// Accept a request: tokenize it and let it wait.
    fn receive(&mut self, mut r: Req, body: &[u8]) {
        r.ban_p1 = self.eot + 1;                 // <|endoftext|> separates pretraining documents: never part of a reply
        let (t, t0) = (tag(&r.id), Instant::now());
        let toks = if r.mark { self.tk.encode_marked(body) } else { Ok(self.tk.encode(&String::from_utf8_lossy(body), true)) };
        let refused = match &toks {
            Err(e) => Some(format!("F {e}")),
            Ok(_) if !(1..=MAX_N).contains(&r.n) => Some(format!("F n must be 1 to {MAX_N}")),
            Ok(_) if r.n > 1 && (r.top_k > 0 || r.top_p < 1.0) => Some("F n > 1 needs GPU sampling: no top_k or top_p".into()),
            Ok(_) if r.n > 1 && self.eng.has_tier() => Some("F n > 1 is not available with --kv-disk".into()),
            Ok(t) if t.is_empty() || t.len() + 2 >= self.eng.max_ctx => Some(format!("P prompt={} cached=0 us=0", t.len())),
            _ => None,
        };
        let Some(l) = refused else { self.waiting.push_back(Waiting { r, toks: toks.unwrap(), since: t0, why: "-" }); return };
        self.line(&t, &l);
        if l.starts_with('P') { self.line(&t, "E context gen=0 think=0 us=0"); }
        self.inbox.finished(&r.id);
    }

    /// Make `i` the context the engine holds. GPU idle.
    fn activate(&mut self, i: usize) {
        if i == self.active { return; }
        let kv = self.convs[i].kv.take().expect("an inactive context has its buffers");
        self.convs[self.active].kv = Some(self.eng.swap_kv(kv));
        self.swap_draft(self.active, i);
        self.active = i;
    }

    fn swap_draft(&self, from: usize, to: usize) {
        let (Some(d), Some(a), Some(b)) = (&self.dspark, &self.convs[from].draft, &self.convs[to].draft) else { return };
        self.eng.draft_swap(a, b);
        *self.eng.draft.borrow_mut() = Some((d.clone(), b.clone()));
    }

    /// Would continuing with `toks` in this context (or, if they start from a parked conversation that reaches `slot` deep, in its
    /// buffers) lose a point of the conversation in it? Then it is another conversation, or goes back in this one.
    fn loses(c: &Conv, toks: &[u32], slot: usize) -> bool {
        let (n, whole) = c.reach(toks);
        let keep = if slot > n { 0 } else { n };
        !(whole && keep == n) && c.points.iter().any(|p| p.n > keep)
    }

    /// Whether another context for `n` tokens fits comfortably.
    fn room(&self, n: usize) -> bool {
        if self.convs.len() >= self.lanes { return false; }
        let (cs, swa) = self.eng.state_bytes();
        let (level, total) = memory();
        let after = level as f64 - (cs + swa + self.eng.full_bytes(n + n / 16)) as f64 / total.max(1) as f64 * 100.0;
        total == 0 || after >= FREE_NEW as f64
    }

    /// The lane for a waiting request: the idle context that reaches deepest into it, if that is its conversation; or else a new
    /// one, if there is room; or else that one, the least recently used first. Err: it waits, for a lane or because a running
    /// prefill is about to compute more of it than is known (that one will leave a point there).
    fn admissible(&mut self, w: usize) -> Result<Option<usize>, &'static str> {
        let toks = &self.waiting[w].toks;
        let slot = self.cache.find(toks, 0).map_or(0, |f| f.1);
        let free = |i: &usize| !self.convs[*i].busy;
        let best = (0..self.convs.len()).filter(free).max_by_key(|&i| (self.convs[i].reach(toks).0, std::cmp::Reverse(self.convs[i].used)));
        let idle = best.filter(|&i| !Self::loses(&self.convs[i], toks, slot))
            .or_else(|| (0..self.convs.len()).filter(free).find(|&i| self.convs[i].points.is_empty() && self.convs[i].live.is_empty()));
        // without the cache, a new context could not share this one's opening
        let idle = if idle.is_none() && !(self.room(toks.len()) && (self.cache.on() || best.is_none_or(|i| self.convs[i].reach(toks).0 == 0))) {
            Some(best.ok_or("lane")?)
        } else { idle };
        if self.cache.on() && !self.jobs.is_empty() {
            let known = self.convs.iter().map(|c| if c.busy { best_point(&c.points, &c.live, toks).map_or(0, |p| p.n) } else { c.reach(toks).0 }).max().unwrap_or(0)
                .max(self.cache.find(toks, 0).map_or(0, |f| f.1)).max(self.cache.disk_reach(toks));
            for j in self.jobs.iter_mut() {
                let c = common(&j.toks, toks).min(toks.len() - 2.min(toks.len())).min(j.toks.len() - 2.min(j.toks.len()));
                if c < known + MIN_SPLIT || j.at + 2 > c { continue; }
                // the point to wait for: there already, or a new one
                if let Some(&(d, _)) = j.cuts.iter().rev().find(|x| x.0 <= c) { if d >= known + MIN_SPLIT && c < d + MIN_SPLIT { return Err("opening"); } }
                if j.cuts.iter().all(|&(d, _)| c + 2 <= d || d + 2 <= c) {
                    let k = j.cuts.iter().position(|x| x.0 > c).unwrap_or(j.cuts.len());
                    j.cuts.insert(k, (c, Kind::Split));
                    return Err("opening");
                }
                if j.cuts.iter().any(|&(d, _)| d <= c && d >= known + MIN_SPLIT) { return Err("opening"); }
            }
        }
        Ok(idle)
    }

    /// Give a request its context: the prefix it can reuse (a live context, or a restore point of it or of a parked conversation,
    /// whichever reaches deepest), and what is left to prefill.
    fn admit(&mut self, w: Waiting, lane: Option<usize>) {
        let t0 = Instant::now();
        let Waiting { r, toks, since, why } = w;
        let wait = since.elapsed();
        let (eng, tk, n) = (self.eng, self.tk, toks.len());
        let got = match lane {
            None => "new",
            Some(i) if self.convs[i].live.is_empty() => "empty",
            Some(i) if Self::loses(&self.convs[i], &toks, self.cache.find(&toks, 0).map_or(0, |f| f.1)) || self.convs[i].reach(&toks).0 == 0 => "taken",
            Some(_) => "own",
        };
        // a point of another context that reaches further than this one and the parked ones: park a copy
        let idle_reach = lane.map_or(0, |i| self.convs[i].reach(&toks).0);
        // where this prompt parts from what is known: worth a restore point, others may share that opening too
        let parts = if self.cache.on() { self.convs.iter().map(|c| common(&c.live, &toks)).max().unwrap_or(0).max(self.cache.shared(&toks)) } else { 0 };
        let mut found = self.cache.find(&toks, idle_reach);
        if self.cache.from_disk(eng, &toks, found.map_or(idle_reach, |f| f.1)) { found = self.cache.find(&toks, idle_reach); }
        if self.cache.on() {
            let have = found.map_or(idle_reach, |f| f.1);
            let other = (0..self.convs.len()).filter(|&i| Some(i) != lane)
                .filter_map(|i| best_point(&self.convs[i].points, &self.convs[i].live, &toks).map(|p| (p.n, i))).filter(|x| x.0 >= have + MIN_HEAD).max();
            if let Some((k, i)) = other {
                self.activate(i);
                let c = &self.convs[i];
                let pts: Vec<Point> = c.points.iter().filter(|p| p.n <= k).cloned().collect();
                self.cache.park(eng, &c.live[..k], &pts);
                found = self.cache.find(&toks, idle_reach);
            }
        }
        let i = match lane {
            Some(i) => { self.activate(i); i }
            None => {
                let (old, prev) = (eng.swap_kv(eng.new_kv()), self.active);
                self.convs[prev].kv = Some(old);
                self.active = self.convs.len();
                let draft = self.dspark.as_ref().map(|_| Rc::new(DraftCtx::new(eng)));
                self.convs.push(Conv { kv: None, sess: Session::new(eng, tk), live: Vec::new(), points: Vec::new(), draft, busy: false, used: 0 });
                self.swap_draft(prev, self.active);
                self.active
            }
        };
        let c = &mut self.convs[i];
        let (in_live, whole) = c.reach(&toks);
        let taken = found.map(|(s, k)| self.cache.take(s, k));
        // this request would lose a restore point of the live conversation (it is another one, or goes back): park it
        let keep = if taken.is_some() { 0 } else { in_live };
        if self.cache.on() && c.points.iter().any(|p| p.n > keep) && !whole {
            if c.sess.n_past == c.live.len() {
                let state = State::capture(eng, c.points.iter().max_by_key(|p| p.n).map(|p| &p.state));
                add_point(&mut c.points, Point { n: c.live.len(), kind: Kind::End, state });
            }
            self.cache.park(eng, &c.live, &c.points);
        }
        let (cached, from) = if let Some(l) = taken {
            let k = found.unwrap().1;
            c.sess = Session::new(eng, tk);
            c.points = l.apply(eng);
            c.sess.n_past = k;
            if let Some(x) = &c.draft { x.lo.set(0); x.at(k); }
            (k, "slot")
        } else if whole {
            (in_live, "live")
        } else if in_live > 0 {
            c.points.iter().find(|p| p.n == in_live).unwrap().state.apply(eng);
            c.sess.n_past = in_live;
            if let Some(x) = &c.draft { x.at(in_live); }
            (in_live, "point")
        } else {
            c.sess = Session::new(eng, tk);
            if let Some(x) = &c.draft { eng.draft_reset(x, 0); }
            (0, "cold")
        };
        c.points.retain(|p| p.n <= cached);
        c.live.clear();
        c.live.extend_from_slice(&toks[..cached]);
        c.busy = true;
        eng.reserve((n + 1).min(eng.max_ctx), true);     // once, not per turn
        if let Some(x) = &c.draft { x.reserve(eng, n + 64); }
        eng.clear_bad_logits();
        // Restore points: two tokens before the end, where the prompt parts from other conversations, and before the first
        // user message (system prompt and tools, which other conversations share). Prefill results don't depend on where a
        // prompt is split, so this matches a whole-prompt prefill bit for bit. Pieces are 2 tokens or more: feed() sends a
        // single one through a decode step, whose rounding differs.
        let mut cuts: Vec<(usize, Kind)> = Vec::new();
        if !self.nosplit {           // (test hook: the whole uncached prompt as one prefill, no points: the reference for proto_test.py)
            if n - cached >= 3 { cuts.push((n - 2, Kind::Last)); }
            if self.cache.on() {
                let head = toks.iter().position(|&t| t == self.user).unwrap_or(0);
                for (c, kind) in [(parts, Kind::Split), (head, Kind::Head)] {
                    let long = if kind == Kind::Head { c >= MIN_HEAD } else { c >= cached + MIN_SPLIT };
                    if long && c >= cached + 2 && cuts.iter().all(|&(d, _)| c + 2 <= d || d + 2 <= c) && c + 2 <= n { cuts.push((c, kind)); }
                }
                cuts.sort_by_key(|c| c.0);
            }
        }
        let pick = Pick { state: r.seed ^ 0x9E37_79B9_7F4A_7C15 };
        self.jobs.push_front(Job { tag: tag(&r.id), r, conv: i, toks, cached, from,
                                   waited: format!("wait={} why={why} lane={got} lanes={}", wait.as_micros(), self.convs.len()), begun: t0, at: cached, cuts: cuts.into(), new_head: None, started: false,
                                   chain: None, spec: None, logits: None, multi: None, rows: None, pick, gen: 0, think_n: 0, thinking: false, budget_hit: false,
                                   t_prefill: t0.elapsed(), t_gen: Duration::ZERO, t_pick: 0.0, t_feed: 0.0 });
    }

    /// One turn of a request (`j`, not in `jobs` meanwhile). Returns the end reason when it is done.
    fn turn(&mut self, j: &mut Job) -> Option<&'static str> {
        self.activate(j.conv);
        let end = self.run_turn(j);
        self.eng.draft_catch_up(self.convs[j.conv].sess.n_past);
        end
    }

    fn run_turn(&mut self, j: &mut Job) -> Option<&'static str> {
        if self.inbox.cancelled(&j.r.id) { return Some("cancel"); }
        let t0 = Instant::now();
        if j.at < j.toks.len() {
            let r = self.prefill_turn(j);
            j.t_prefill += t0.elapsed();
            if r.is_some() || j.at < j.toks.len() { return r; }
            // h: a hash of the last position's logits, so tests can compare prefill paths bit for bit
            let h = self.eng.logits().iter().fold(0xcbf29ce484222325u64, |a, x| (a ^ x.to_bits() as u64).wrapping_mul(0x100000001b3));
            self.line(&j.tag, &format!("P prompt={} cached={} us={} h={h:016x} from={} {}", j.toks.len(), j.cached, j.t_prefill.as_micros(), j.from, j.waited));
        }
        let t1 = Instant::now();
        let r = self.gen_turn(j);
        j.t_gen += t1.elapsed();
        r
    }

    /// Prefill: everything, or QUANTUM tokens if others run.
    fn prefill_turn(&mut self, j: &mut Job) -> Option<&'static str> {
        let (eng, alone) = (self.eng, self.jobs.is_empty());
        let c = &mut self.convs[j.conv];
        let mut left = if alone { usize::MAX } else { QUANTUM };
        while j.at < j.toks.len() && left > 0 {
            let to = j.cuts.front().map_or(j.toks.len(), |c| c.0);
            eng.draft_local.set(to.saturating_sub(1023));        // the drafter's windows where a point may be taken
            let want = if to - j.at <= left.saturating_add(1) { to - j.at } else { left.max(2) };      // never leaves one token
            let piece = &j.toks[j.at..j.at + want];
            let (inbox, lanes) = (&mut self.inbox, self.lanes);
            let fed = if want == 1 || self.nosplit { feed(eng, &mut c.sess, piece); want } else {
                c.sess.prefill_until(piece, &mut || inbox.cancelled(&j.r.id) || (lanes > 1 && !inbox.new.is_empty()))
            };
            c.live.extend_from_slice(&piece[..fed]);
            j.at += fed;
            left = left.saturating_sub(fed);
            if eng.bad_logits() { return Some("error"); }
            if j.cuts.front().is_some_and(|c| c.0 == j.at) {
                let (n, kind) = j.cuts.pop_front().unwrap();
                let p = Point { n, kind, state: State::capture(eng, c.points.iter().max_by_key(|p| p.n).map(|p| &p.state)) };
                if kind == Kind::Head { j.new_head = Some(p.clone()); }
                add_point(&mut c.points, p);
            }
            if inbox.cancelled(&j.r.id) { return Some("cancel"); }
            if lanes > 1 && !inbox.new.is_empty() { break; }
        }
        None
    }

    /// Generation: to the end, or for a slice if others run, or until a request arrives.
    fn gen_turn(&mut self, j: &mut Job) -> Option<&'static str> {
        let (eng, tk, think, end) = (self.eng, self.tk, self.think, self.end);
        if !j.started {
            j.started = true;
            // the working memory of prefills, unless another needs it soon
            if self.jobs.iter().all(|o| o.at == o.toks.len()) { eng.release_batch(); }
            if eng.bad_logits() { return Some("error"); }
        }
        let gpu = self.gpu_path && j.r.top_k == 0 && j.r.top_p >= 1.0;
        let c = &mut self.convs[j.conv];
        let (inbox, out) = (std::cell::RefCell::new(&mut self.inbox), &mut self.out);
        let id = j.r.id.clone();
        let (lanes, others, slice, t0) = (self.lanes, !self.jobs.is_empty(), self.slice, Instant::now());
        let mut stop = || inbox.borrow_mut().cancelled(&id);
        let mut yields = || lanes > 1 && ((others && t0.elapsed() >= slice) || !inbox.borrow().new.is_empty());
        if j.r.n > 1 && !self.multi_seq { return gen_rows(eng, c, j, tk, think, end, out, &mut stop, &mut yields); }
        if j.r.n > 1 {
            // several samples, one after another, each from the prompt's state (parse_req made sure gpu holds)
            loop {
                if j.multi.is_none() {
                    j.multi = Some(Multi { i: 0, seed: j.r.seed, p: c.sess.n_past, state: State::capture(eng, None), logits: eng.logits().to_vec(),
                                           ents: Vec::new(), gen: 0, think: 0, reason: None });
                }
                let r = gen_chained(eng, c, j, tk, think, end, out, &mut stop, &mut yields)?;     // None: paused
                let m = j.multi.as_mut().unwrap();
                let (mean, tail, worst) = ent_stats(&m.ents);
                writeln!(out, "{}e {} {r} gen={} think={} seed={} ent_mean={mean:.4} ent_tail={tail:.4} ent_worst={worst:.4}", j.tag, m.i, j.gen, j.think_n, j.r.seed).unwrap();
                out.flush().unwrap();
                m.gen += j.gen; m.think += j.think_n;
                if r != "stop" && m.reason.is_none() { m.reason = Some(r); }
                m.i += 1;
                if r == "cancel" || r == "error" || m.i == j.r.n {
                    j.gen = m.gen; j.think_n = m.think;
                    return Some(if r == "cancel" || r == "error" { r } else { m.reason.unwrap_or("stop") });
                }
                // back to the prompt's end for the next sample
                m.state.apply(eng);
                eng.set_logits(&m.logits);
                c.sess.n_past = m.p;
                c.live.truncate(m.p);
                if let Some(x) = &c.draft { x.n.set(x.n.get().min(m.p)); }
                m.ents.clear();
                j.r.seed = sample_seed(m.seed, m.i);
                j.chain = None;
                j.gen = 0; j.think_n = 0; j.thinking = false; j.budget_hit = false;
            }
        }
        if let (true, Some(d)) = (gpu, self.dspark.as_ref()) {
            eng.ensure_batch(VERIFY_BATCH);      // the verify pass runs in the batch arena
            let x = c.draft.clone().unwrap();
            return gen_dspark(eng, d, &x, self.depth, &mut c.sess, &mut c.live, &j.r, tk, think, end, &mut stop, &mut yields, &mut j.spec, out, &j.tag, &mut j.gen, &mut j.think_n);
        }
        if gpu { return gen_chained(eng, c, j, tk, think, end, out, &mut stop, &mut yields); }
        // one step at a time: the logits come back to the CPU for sampling and the budget
        let r = &j.r;
        loop {
            if j.gen >= r.max || c.sess.n_past + 2 >= eng.max_ctx { return Some("length"); }
            let saved = j.logits.take();
            let lg = saved.as_deref().unwrap_or_else(|| eng.logits());
            if eng.bad_logits() || lg.iter().any(|x| !x.is_finite()) { return Some("error"); }
            let tok = if j.thinking && r.budget > 0 && j.think_n >= r.budget {
                j.budget_hit = true;
                end
            } else {
                let tp = Instant::now();
                let t = j.pick.pick(lg, eng.softcap, r, if j.budget_hit { Some(think) } else { None });
                j.t_pick += tp.elapsed().as_secs_f64();
                t
            };
            if tok == tk.eos { return Some("stop"); }
            writeln!(out, "{}T {tok} {} {}", j.tag, if tk.is_special(tok) { 's' } else { 'n' }, hex(&tk.decode_bytes(tok))).unwrap();
            out.flush().unwrap();
            j.gen += 1;
            if tok == think { j.thinking = true; } else if tok == end { j.thinking = false; } else if j.thinking { j.think_n += 1; }
            let tf = Instant::now();
            feed(eng, &mut c.sess, &[tok]);
            j.t_feed += tf.elapsed().as_secs_f64();
            c.live.push(tok);
            if c.draft.as_ref().is_some_and(|x| c.sess.n_past >= x.n.get() + 2048) {
                let lg = eng.logits().to_vec();      // the commit leaves them alone, but read them first
                eng.draft_catch_up(c.sess.n_past);
                j.logits = Some(lg);
            }
            if stop() { return Some("cancel"); }
            if yields() { j.logits = Some(eng.logits().to_vec()); return None; }
        }
    }

    fn finish(&mut self, j: Job, reason: &'static str) {
        let eng = self.eng;
        self.clock += 1;
        let c = &mut self.convs[j.conv];
        c.busy = false;
        c.used = self.clock;
        // also when the step after the last token failed: the reply is fine, the state it left is not
        let lost = crate::metal::gpu_failed();
        if reason == "error" || eng.bad_logits() {
            // the K/V cache, the conv state and the snapshot may hold the NaNs: the next request starts from nothing
            eng.scrub();
            c.sess = Session::new(eng, self.tk);
            c.live.clear();
            c.points.clear();
            if let Some(x) = &c.draft { eng.draft_reset(x, 0); }
        }
        let dirty = c.points.is_empty();
        if self.prof && j.gen > 0 {
            let g = j.gen as f64;
            eprintln!("[serve prof] ctx={} gen={} pick={:.3}ms feed={:.3}ms per token, total {:.3}ms", c.sess.n_past, j.gen, j.t_pick * 1e3 / g,
                      j.t_feed * 1e3 / g, j.t_gen.as_secs_f64() * 1e3 / g);
        }
        let paused = j.begun.elapsed().saturating_sub(j.t_prefill + j.t_gen);
        self.line(&j.tag, &format!("E {reason} gen={} think={} us={} paused={} free={}", j.gen, j.think_n, j.t_gen.as_micros(), paused.as_micros(), memory().0));
        self.inbox.finished(&j.r.id);
        if lost && !eng.gpu_works() {
            eprintln!("[serve] the GPU refuses this process's work: exiting, for a restart");
            self.cache.flush();
            std::process::exit(1);
        }
        eng.clear_bad_logits();      // the failure, if any, was this context's: the others run on
        if self.jobs.is_empty() { eng.release_batch(); }     // a request cancelled in its prefill
        // a new system prompt: save it as a cartridge, now that the reply is out
        if let Some(p) = j.new_head.filter(|p| p.n >= MIN_DISK && !dirty) { self.cache.to_disk(eng, &j.toks, &p); }
    }

    /// Nothing to do for a while, or memory is short: keep only the context used last, and park the others.
    fn trim(&mut self) {
        let last = (0..self.convs.len()).max_by_key(|&i| self.convs[i].used).unwrap();
        for i in 0..self.convs.len() {
            if i == last || !self.cache.on() || self.convs[i].points.is_empty() { continue; }
            self.activate(i);
            let c = &mut self.convs[i];
            if c.sess.n_past == c.live.len() {
                let state = State::capture(self.eng, c.points.iter().max_by_key(|p| p.n).map(|p| &p.state));
                add_point(&mut c.points, Point { n: c.live.len(), kind: Kind::End, state });
            }
            self.cache.park(self.eng, &c.live, &c.points);
        }
        self.activate(last);
        let c = self.convs.swap_remove(last);
        self.convs = vec![c];
        self.active = 0;
    }
}

fn tag(id: &str) -> String { if id.is_empty() { String::new() } else { format!("@{id} ") } }

/// how much of the Mac's memory is free or can be reclaimed at once, in percent, and its size in bytes (0: unknown)
fn memory() -> (usize, usize) {
    if let Some(v) = std::env::var("INKSERVE_FREE").ok().and_then(|v| v.parse().ok()) { return (v, 1 << 37); }        // test hook
    fn ask<T: Default>(name: &std::ffi::CStr) -> Option<T> {
        let (mut v, mut len) = (T::default(), std::mem::size_of::<T>());
        let r = unsafe { libc::sysctlbyname(name.as_ptr(), &mut v as *mut T as *mut _, &mut len, std::ptr::null_mut(), 0) };
        (r == 0 && len == std::mem::size_of::<T>()).then_some(v)
    }
    match (ask::<i32>(c"kern.memorystatus_level"), ask::<u64>(c"hw.memsize")) { (Some(l), Some(t)) => (l.max(0) as usize, t as usize), _ => (100, 0) }
}
