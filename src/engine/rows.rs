//! Several samples of one prompt decoded side by side ("rows"). Each row has its own copy of everything a decode step
//! writes: the decode arena (activations, logits, the entropy ring), the convolution state, the sliding-window rings, the
//! full-attention K/V and a token stripe (its tokens and its sampler state). One allocation per kind holds all rows; while
//! row r is being encoded, `bind` and `bind_kv` bind that allocation at row r's offset, so every kernel sees row r exactly
//! as it would see the engine's own buffers, and a row's tokens are bit for bit those of a single decode from the same
//! state with the same sampler arguments.
//!
//! The rows start as copies of the engine's current context (`rows_begin`), which they never write: when they are done the
//! context is still the prompt's. The K/V capacity is fixed for their lifetime (reserve before beginning).

use super::*;

/// a row's buffers start at multiples of this (Metal offsets must be aligned; 4 KiB keeps pages apart)
const ALIGN: usize = 4096;
/// each row's block of the last-threadgroup counters (buffer 7): rows run concurrently, so they can't share them
const CTR_BYTES: usize = 4096 * 4;

pub struct Rows {
    act: Buf, cs: Buf, swa: Buf, full: Buf, toks: Buf, ctr: Buf,
    astr: usize, csl: usize, swal: usize, fulll: usize, tstr: usize,
    swa_cap: usize, full_cap: usize,
    taps_were: bool,
}

impl Engine {
    /// Copy the current context into `n` rows (GPU idle). Positions up to the current K/V capacity are available to them.
    pub fn rows_begin(&self, n: usize) {
        assert!(self.tier.is_none(), "rows: no disk tier");
        assert!(self.rows.borrow().is_none(), "rows: already begun");
        let al = |x: usize| x.div_ceil(ALIGN) * ALIGN;
        let (astr, csl, swal, fulll, tstr) = (al(self.ar.total as usize * 4), al(self.cs.borrow().length()), al(self.kv_swa.borrow().length()),
                                              al(self.kv_full.borrow().length()), al(self.toks.length()));
        let copy = |src: &Buf, len: usize, stride: usize| -> Buf {
            let b = self.gpu.buffer(n * stride);
            for r in 0..n { unsafe { std::ptr::copy_nonoverlapping(src.contents().as_ptr() as *const u8, (b.contents().as_ptr() as *mut u8).add(r * stride), len); } }
            b
        };
        let rows = Rows {
            act: copy(&self.act.borrow(), self.ar.total as usize * 4, astr),
            cs: copy(&self.cs.borrow(), self.cs.borrow().length(), csl),
            swa: copy(&self.kv_swa.borrow(), self.kv_swa.borrow().length(), swal),
            full: copy(&self.kv_full.borrow(), self.kv_full.borrow().length(), fulll),
            toks: copy(&self.toks, self.toks.length(), tstr),
            ctr: self.gpu.buffer(n * CTR_BYTES),          // zeroed: the counters are idle between kernels
            astr, csl, swal, fulll, tstr, swa_cap: self.swa_cap.get(), full_cap: self.full_cap.get(),
            taps_were: self.taps_on.replace(false),       // the tap ring is the context's: rows don't write it
        };
        *self.rows.borrow_mut() = Some(rows);
    }
    /// Drop the rows (GPU idle); the engine's context is as it was before `rows_begin`.
    pub fn rows_end(&self) {
        if let Some(r) = self.rows.borrow_mut().take() { self.taps_on.set(r.taps_were); }
        self.row.set(None);
    }
    /// Bind row r's buffers (2: arena, 3: sliding rings, 4: conv state, 6: tokens) instead of the context's, if a row is active.
    pub(super) fn bind_row(&self, e: &Enc) -> bool {
        let Some(r) = self.row.get() else { return false };
        let b = self.rows.borrow();
        let x = b.as_ref().unwrap();
        e.buf(&x.act, r * x.astr, 2); e.buf(&x.swa, r * x.swal, 3); e.buf(&x.cs, r * x.csl, 4); e.buf(&x.toks, r * x.tstr, 6);
        true
    }
    pub(super) fn bind_row_kv(&self, e: &Enc, swa: bool) -> bool {
        let Some(r) = self.row.get() else { return false };
        let b = self.rows.borrow();
        let x = b.as_ref().unwrap();
        if swa { e.buf(&x.swa, r * x.swal, 3); } else { e.buf(&x.full, r * x.fulll, 3); }
        true
    }
    /// Encode, for each (row, sampler arguments): the decode step that consumes toks[pos] and draws toks[pos + 1]. All rows
    /// go through one encoding of the step: each dispatch once per row (`fan`), then one barrier, so the rows overlap on
    /// the GPU. INK_ROWS_SERIAL=1 encodes them one after another instead (the same results).
    pub fn encode_step_rows(&self, cb: &CmdBuf, pos: usize, rows: &[(usize, SampArgs)]) {
        self.rows_check(pos);
        let saved = self.samp.get();
        if std::env::var("INK_ROWS_SERIAL").is_ok() {
            for &(r, s) in rows {
                self.row.set(Some(r));
                self.samp.set(Some(s));
                self.encode_step(cb, pos, true, true);
            }
            self.row.set(None);
        } else {
            *self.fan.borrow_mut() = rows.to_vec();
            self.encode_step(cb, pos, true, true);
            self.fan.borrow_mut().clear();
        }
        self.samp.set(saved);
    }
    /// Encode, for each (row, sampler arguments): the draw of toks[pos + 1] from the row's logits (the prompt's, at first).
    pub fn encode_sample_rows(&self, cb: &CmdBuf, pos: usize, rows: &[(usize, SampArgs)]) {
        self.rows_check(pos);
        let saved = self.samp.get();
        *self.fan.borrow_mut() = rows.to_vec();
        self.encode_sample(cb, pos);
        self.fan.borrow_mut().clear();
        self.samp.set(saved);
    }
    /// bind row r's buffers for a fanned dispatch (2: arena, 3: the K/V kind the layer bound, 4: conv state, 6: tokens,
    /// 7: counters)
    pub(super) fn bind_fan_row(&self, e: &Enc, r: usize) {
        let b = self.rows.borrow();
        let x = b.as_ref().unwrap();
        e.buf(&x.act, r * x.astr, 2); e.buf(&x.cs, r * x.csl, 4); e.buf(&x.toks, r * x.tstr, 6); e.buf(&x.ctr, r * CTR_BYTES, 7);
        if self.kv_full_bound.get() { e.buf(&x.full, r * x.fulll, 3); } else { e.buf(&x.swa, r * x.swal, 3); }
    }
    fn rows_check(&self, pos: usize) {
        let b = self.rows.borrow();
        let x = b.as_ref().expect("rows: not begun");
        assert!(x.swa_cap == self.swa_cap.get() && x.full_cap == self.full_cap.get(), "rows: the K/V capacity changed");
        assert!(pos < self.kv_capacity(), "rows: K/V capacity");
    }
    fn row_i32(&self, r: usize, i: usize) -> i32 {
        let b = self.rows.borrow();
        let x = b.as_ref().unwrap();
        unsafe { *((x.toks.contents().as_ptr() as *const u8).add(r * x.tstr) as *const i32).add(i) }
    }
    pub fn row_token_at(&self, r: usize, i: usize) -> u32 { self.row_i32(r, i) as u32 }
    pub fn row_set_tokens(&self, r: usize, start: usize, toks: &[u32]) {
        let b = self.rows.borrow();
        let x = b.as_ref().unwrap();
        let p = unsafe { (x.toks.contents().as_ptr() as *mut u8).add(r * x.tstr) as *mut i32 };
        for (i, &t) in toks.iter().enumerate() { unsafe { *p.add(start + i) = t as i32; } }
    }
    pub fn row_bad_logits(&self, r: usize) -> bool { self.row_i32(r, self.max_ctx + 12) != 0 || gpu_failed() }
    pub fn row_entropy_at(&self, r: usize, q: usize) -> f32 {
        let b = self.rows.borrow();
        let x = b.as_ref().unwrap();
        unsafe { *((x.act.contents().as_ptr() as *const u8).add(r * x.astr) as *const f32).add(self.ar.ent as usize + q % ENT_RING) }
    }
}

impl Engine {
    /// Take the rows out of the engine (a request pausing while others run), and put them back.
    pub fn rows_take(&self) -> Option<Rows> { self.row.set(None); self.rows.borrow_mut().take() }
    pub fn rows_put(&self, r: Rows) { assert!(self.rows.borrow().is_none()); *self.rows.borrow_mut() = Some(r); }
}
