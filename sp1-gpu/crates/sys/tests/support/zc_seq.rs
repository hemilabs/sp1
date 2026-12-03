//! I3b: random inputs and the CPU model of the zerocheck interpreter kernels
//! (`metal/kernels/zerocheck_seq.metal`, ported from `sys/lib/zerocheck/sequential.cu`), shared by
//! `tests/metal_i3b.rs` (production launch path) and `tests/metal_stress.rs` (the `zerocheck_seq`
//! stress family, raw dispatch). Pure host code: the callers upload the arrays.
//!
//! The model follows CUDA's `run_chunk_bytecode` (`sequential.cu:50-121`): operand forwarding
//! (`DAG_FLAG_A_PREV`/`B_PREV` read the previous instruction's value, `NO_STORE` skips the
//! register write), asserts summed right after their defining instruction, then
//! `zerocheck_fused_sequential` (`:123-224`, nodes {0, 2, 4}, inline GKR sweep, eq weight, lambda)
//! and `zerocheck_fused_sequential_bivariate` (`:542-616`, the 12 nodes of {0, 1, 2, 4}^2 by
//! bilinear interpolation of each row quadruple, missing rows zero). Values are modelled in the
//! extension field: base-field operations embed exactly, so one model serves both trace fields.

use slop_algebra::{AbstractExtensionField, AbstractField};
use sp1_primitives::{SP1ExtensionField, SP1Field};

pub type F = SP1Field;
pub type EF = SP1ExtensionField;

pub const P: u32 = 0x7f00_0001;

pub const OP_LEAF: u8 = 0;
pub const OP_CONST: u8 = 1;
pub const OP_PUBLIC: u8 = 2;
pub const OP_ADD: u8 = 3;
pub const OP_SUB: u8 = 4;
pub const OP_MUL: u8 = 5;
pub const OP_NEG: u8 = 6;
pub const OP_MUL_CONST: u8 = 7;

pub const FLAG_A_PREV: u8 = 1;
pub const FLAG_B_PREV: u8 = 2;
pub const FLAG_NO_STORE: u8 = 4;

pub const LEAF_PREP: u8 = 2;
pub const LEAF_MAIN: u8 = 4;

/// The bivariate nodes `(cx, cy, cxy)` (bivariate.cuh; `ZEROCHECK_CONSTRAINT_NODES`).
pub const NODES: [(u32, u32, u32); 12] = [
    (0, 2, 0),
    (0, 4, 0),
    (1, 2, 2),
    (1, 4, 4),
    (2, 0, 0),
    (2, 1, 2),
    (2, 2, 4),
    (2, 4, 8),
    (4, 0, 0),
    (4, 1, 4),
    (4, 2, 8),
    (4, 4, 16),
];

// ---- device structs (zerocheck/src/prover.rs, air/src/ir; MSL: metal/include/zerocheck) --------

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct DagInstr {
    pub opcode: u8,
    pub pad: u8,
    pub out: u16,
    pub a: u16,
    pub b: u16,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct LeafRef {
    pub source: u8,
    pub pad: u8,
    pub col: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct ChunkStatic {
    pub instrs: u64,
    pub leaves: u64,
    pub consts: u64,
    pub publics: u64,
    pub assert_pos: u64,
    pub assert_alphas: u64,
    pub n_instrs: u32,
    pub n_asserts: u32,
    pub chip_idx: u32,
    pub gkr_main_width: u32,
    pub gkr_prep_width: u32,
    pub chip_alpha_offset: u32,
    pub coop_code: u64,
    pub coop_level_starts: u64,
    pub coop_assert_slots: u64,
    pub coop_n_levels: u32,
    pub coop_n_phys: u32,
    /// hemilabs/sp1 #22's top-degree descriptor (`ChunkStatic::inf`): always null on Metal.
    pub inf: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct ChipLayout {
    pub main_ptr: u64,
    pub preprocessed_ptr: u64,
    pub height: u32,
    pub pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct BlockDispatch {
    pub chunk_id: u32,
    pub row_offset: u32,
    pub n_rows: u32,
}

/// SplitMix64: deterministic inputs.
pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    pub fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }

    /// Field elements; the first draws are the edge values 0, 1, 2, P - 1, P - 2, (P - 1) / 2,
    /// (P + 1) / 2.
    pub fn felts(&mut self, n: usize) -> Vec<F> {
        const EDGES: [u32; 7] = [0, 1, 2, P - 1, P - 2, (P - 1) / 2, P.div_ceil(2)];
        (0..n)
            .map(|i| {
                let v = if i < EDGES.len() { EDGES[i] } else { (self.next() % P as u64) as u32 };
                F::from_canonical_u32(v)
            })
            .collect()
    }

    pub fn exts(&mut self, n: usize) -> Vec<EF> {
        let b = self.felts(4 * n);
        (0..n).map(|i| EF::from_base_slice(&[b[i], b[n + i], b[2 * n + i], b[3 * n + i]])).collect()
    }
}

// ---- one chunk ---------------------------------------------------------------------------------

/// One chunk's bytecode and its tables.
#[derive(Clone)]
pub struct Chunk {
    pub chip_idx: u32,
    pub instrs: Vec<DagInstr>,
    pub leaves: Vec<LeafRef>,
    pub consts: Vec<F>,
    pub publics: Vec<u32>,
    pub assert_pos: Vec<u16>,
    pub assert_alphas: Vec<u32>,
    pub alpha_offset: u32,
    pub gkr_main_width: u32,
    pub gkr_prep_width: u32,
}

/// Shape parameters of a random chunk.
#[derive(Clone, Copy)]
pub struct ChunkShape {
    pub n_instrs: usize,
    /// Registers are in [0, max_reg); the top one is always used.
    pub max_reg: u16,
    pub main_width: u32,
    pub prep_width: u32,
    pub n_public_values: u32,
    pub n_alphas: u32,
    /// The inline GKR widths (the carrier chunk of a narrow chip).
    pub gkr: (u32, u32),
}

/// A random chunk with register reuse, forwarding flags (with garbage in the operand fields they
/// replace), stores skipped by `NO_STORE`, and 0-2 asserts per instruction. Registers are read
/// only after a store in the same chunk, so every run defines them before use.
pub fn random_chunk(rng: &mut Rng, chip_idx: u32, s: ChunkShape) -> Chunk {
    let consts = rng.felts(13);
    let publics: Vec<u32> =
        (0..7).map(|_| rng.below(u64::from(s.n_public_values)) as u32).collect();
    let mut leaves: Vec<LeafRef> = Vec::new();
    let n_cols = s.main_width + s.prep_width;
    let mut written: Vec<u16> = Vec::new();
    let mut instrs = Vec::new();
    let (mut assert_pos, mut assert_alphas) = (Vec::new(), Vec::new());
    let alpha_offset = rng.below(u64::from(s.n_alphas / 4).max(1)) as u32;
    let max_alpha = s.n_alphas - alpha_offset;
    for i in 0..s.n_instrs {
        let have_prev = i > 0;
        let can_read = have_prev || !written.is_empty();
        let mut op = if can_read { rng.below(8) as u8 } else { rng.below(3) as u8 };
        if op == OP_LEAF && n_cols == 0 {
            op = OP_CONST;
        }
        // An operand: the previous value (flag) or a stored register.
        let operand = |rng: &mut Rng, flag: u8, pad: &mut u8| -> u16 {
            if have_prev && (written.is_empty() || rng.below(4) == 0) {
                *pad |= flag;
                // Garbage the kernel must ignore, sometimes beyond the tier.
                rng.next() as u16
            } else {
                written[rng.below(written.len() as u64) as usize]
            }
        };
        let mut pad = 0u8;
        let (a, b) = match op {
            OP_LEAF => {
                let idx = if !leaves.is_empty() && rng.below(3) == 0 {
                    rng.below(leaves.len() as u64) as u16
                } else {
                    let c = rng.below(u64::from(n_cols)) as u32;
                    leaves.push(if c < s.main_width {
                        LeafRef { source: LEAF_MAIN, pad: 0, col: c }
                    } else {
                        LeafRef { source: LEAF_PREP, pad: 0, col: c - s.main_width }
                    });
                    (leaves.len() - 1) as u16
                };
                (idx, rng.next() as u16)
            }
            OP_CONST => (rng.below(consts.len() as u64) as u16, rng.next() as u16),
            OP_PUBLIC => (rng.below(publics.len() as u64) as u16, rng.next() as u16),
            OP_NEG => (operand(rng, FLAG_A_PREV, &mut pad), rng.next() as u16),
            OP_MUL_CONST => {
                (operand(rng, FLAG_A_PREV, &mut pad), rng.below(consts.len() as u64) as u16)
            }
            _ => {
                let a = operand(rng, FLAG_A_PREV, &mut pad);
                let b = operand(rng, FLAG_B_PREV, &mut pad);
                (a, b)
            }
        };
        let store = i + 1 == s.n_instrs || rng.below(5) != 0;
        let out = if !store {
            pad |= FLAG_NO_STORE;
            rng.next() as u16
        } else if i % 17 == 3 {
            s.max_reg - 1
        } else {
            rng.below(u64::from(s.max_reg)) as u16
        };
        if store && !written.contains(&out) {
            written.push(out);
        }
        instrs.push(DagInstr { opcode: op, pad, out, a, b });
        for _ in 0..[0, 0, 1, 2][rng.below(4) as usize] {
            assert_pos.push(i as u16);
            assert_alphas.push(rng.below(u64::from(max_alpha)) as u32);
        }
    }
    // Make sure the top register is stored at least once.
    if let Some(last) = instrs.iter_mut().rev().find(|x| x.pad & FLAG_NO_STORE == 0) {
        if !written.contains(&(s.max_reg - 1)) {
            last.out = s.max_reg - 1;
        }
    }
    Chunk {
        chip_idx,
        instrs,
        leaves,
        consts,
        publics,
        assert_pos,
        assert_alphas,
        alpha_offset,
        gkr_main_width: s.gkr.0,
        gkr_prep_width: s.gkr.1,
    }
}

/// The chunk's constraint accumulator for one row position, with `leaf` giving each leaf's
/// interpolated value (CUDA's `run_chunk_bytecode`).
pub fn run_chunk(c: &Chunk, pv: &[F], alphas: &[EF], leaf: impl Fn(&LeafRef) -> EF) -> EF {
    // Stored registers are below the tier (at most 128 here); unstored ones are None.
    let mut regs: Vec<Option<EF>> = vec![None; 256];
    let mut prev = EF::zero();
    let mut acc = EF::zero();
    let mut k = 0;
    for (i, ins) in c.instrs.iter().enumerate() {
        let f = ins.pad;
        let reg = |r: u16| regs[r as usize].expect("register read before a store");
        let va = || if f & FLAG_A_PREV != 0 { prev } else { reg(ins.a) };
        let vb = || if f & FLAG_B_PREV != 0 { prev } else { reg(ins.b) };
        let x = match ins.opcode {
            OP_LEAF => leaf(&c.leaves[ins.a as usize]),
            OP_CONST => EF::from_base(c.consts[ins.a as usize]),
            OP_PUBLIC => EF::from_base(pv[c.publics[ins.a as usize] as usize]),
            OP_ADD => va() + vb(),
            OP_SUB => va() - vb(),
            OP_MUL => va() * vb(),
            OP_NEG => EF::zero() - va(),
            OP_MUL_CONST => va() * EF::from_base(c.consts[ins.b as usize]),
            _ => unreachable!(),
        };
        if f & FLAG_NO_STORE == 0 {
            regs[ins.out as usize] = Some(x);
        }
        prev = x;
        while k < c.assert_pos.len() && c.assert_pos[k] as usize == i {
            acc += alphas[(c.alpha_offset + c.assert_alphas[k]) as usize] * x;
            k += 1;
        }
    }
    acc
}

// ---- a whole launch ----------------------------------------------------------------------------

/// The inputs of one interpreter launch.
pub struct Case {
    /// The trace is in the extension field (rounds 1+, `_ext_` kernels).
    pub ext: bool,
    pub trace_felt: Vec<F>,
    pub trace_ext: Vec<EF>,
    pub layouts: Vec<ChipLayout>,
    pub chunks: Vec<Chunk>,
    pub dispatch: Vec<BlockDispatch>,
    pub public_values: Vec<F>,
    pub alphas: Vec<EF>,
    pub lagrange: Vec<EF>,
    pub lambda: Vec<EF>,
    pub gkr_powers: Vec<EF>,
    pub rest_point_dim: u32,
}

/// A chip of a case: (main width, preprocessed width, height).
pub type ChipShape = (u32, u32, u32);

pub struct CaseShape<'a> {
    pub ext: bool,
    pub bivariate: bool,
    pub chips: &'a [ChipShape],
    pub chunks_per_chip: usize,
    pub n_instrs: usize,
    pub max_reg: u16,
    /// Rows (pairs, or quadruples for the bivariate kernel) per dispatch tile.
    pub tile: u32,
    pub rest_point_dim: u32,
}

impl Case {
    pub fn random(rng: &mut Rng, s: &CaseShape) -> Case {
        let mut layouts = Vec::new();
        let mut offset = 0u64;
        for &(mw, pw, h) in s.chips {
            assert!(h % 2 == 0, "heights are even");
            let main_ptr = offset;
            offset += u64::from(mw) * u64::from(h);
            let preprocessed_ptr = offset;
            offset += u64::from(pw) * u64::from(h);
            layouts.push(ChipLayout { main_ptr, preprocessed_ptr, height: h, pad: 0 });
        }
        // Guard elements after the last chip: an unguarded read past a chip reads values the
        // model never uses.
        let n = offset as usize + 64;
        let (trace_felt, trace_ext) =
            if s.ext { (Vec::new(), rng.exts(n)) } else { (rng.felts(n), Vec::new()) };
        let public_values = rng.felts(9);
        let alphas = rng.exts(97);
        let max_width = s.chips.iter().map(|c| c.0 + c.1).max().unwrap_or(0) as usize;
        let gkr_powers = rng.exts(max_width.max(1));
        let lambda = rng.exts(s.chips.len());
        let lagrange = rng.exts(1 << s.rest_point_dim);
        let mut chunks = Vec::new();
        let mut dispatch = Vec::new();
        for (chip, &(mw, pw, h)) in s.chips.iter().enumerate() {
            for j in 0..s.chunks_per_chip {
                // The first chunk of a chip carries random inline GKR widths (univariate only).
                let gkr = if j == 0 && !s.bivariate && rng.below(2) == 0 {
                    (rng.below(u64::from(mw) + 1) as u32, rng.below(u64::from(pw) + 1) as u32)
                } else {
                    (0, 0)
                };
                let n_instrs = if (chip + j) % 5 == 4 { 0 } else { s.n_instrs };
                let shape = ChunkShape {
                    n_instrs,
                    max_reg: s.max_reg,
                    main_width: mw,
                    prep_width: pw,
                    n_public_values: public_values.len() as u32,
                    n_alphas: alphas.len() as u32,
                    gkr,
                };
                let chunk_id = chunks.len() as u32;
                chunks.push(random_chunk(rng, chip as u32, shape));
                let rows = if s.bivariate { h.div_ceil(4) } else { h / 2 };
                let mut off = 0;
                while off < rows {
                    let take = s.tile.min(rows - off);
                    dispatch.push(BlockDispatch { chunk_id, row_offset: off, n_rows: take });
                    off += take;
                }
            }
        }
        Case {
            ext: s.ext,
            trace_felt,
            trace_ext,
            layouts,
            chunks,
            dispatch,
            public_values,
            alphas,
            lagrange,
            lambda,
            gkr_powers,
            rest_point_dim: s.rest_point_dim,
        }
    }

    fn t(&self, i: u64) -> EF {
        if self.ext {
            self.trace_ext[i as usize]
        } else {
            EF::from_base(self.trace_felt[i as usize])
        }
    }

    fn base(lay: &ChipLayout, leaf: &LeafRef) -> u64 {
        if leaf.source == LEAF_MAIN {
            lay.main_ptr
        } else {
            lay.preprocessed_ptr
        }
    }

    /// interp_load_pair: node e in {0, 1, 2} is the point {0, 2, 4}.
    fn pair(&self, base: u64, col: u32, height: u32, row: u32, e: u32) -> EF {
        let i = base + u64::from(col) * u64::from(height) + u64::from(row << 1);
        let (z, o) = (self.t(i), self.t(i + 1));
        z + (o - z) * F::from_canonical_u32(2 * e)
    }

    /// interp_load_quad at node `e`; rows 2 and 3 are zero unless the quadruple is full.
    fn quad(&self, base: u64, col: u32, height: u32, quad: u32, e: usize) -> EF {
        let qb = base + u64::from(col) * u64::from(height) + (u64::from(quad) << 2);
        let full = ((quad << 2) | 3) < height;
        let r00 = self.t(qb);
        let r01 = self.t(qb + 1);
        let (r10, r11) =
            if full { (self.t(qb + 2), self.t(qb + 3)) } else { (EF::zero(), EF::zero()) };
        let (cx, cy, cxy) = NODES[e];
        let c = |v: u32| F::from_canonical_u32(v);
        let dy = r01 - r00;
        let dx = r10 - r00;
        let dxy = (r11 - r10) - dy;
        r00 + dx * c(cx) + dy * c(cy) + dxy * c(cxy)
    }

    /// `zerocheck_fused_sequential`: 3 partials per tile (eval point e of tile t at 3 t + e).
    pub fn univariate_model(&self) -> Vec<EF> {
        let limit = 1u32 << self.rest_point_dim;
        let mut out = Vec::with_capacity(3 * self.dispatch.len());
        for d in &self.dispatch {
            let c = &self.chunks[d.chunk_id as usize];
            let lay = &self.layouts[c.chip_idx as usize];
            for e in 0..3u32 {
                let mut sum = EF::zero();
                for row in d.row_offset..d.row_offset + d.n_rows {
                    if row >= limit {
                        continue;
                    }
                    let mut acc = run_chunk(c, &self.public_values, &self.alphas, |l| {
                        self.pair(Self::base(lay, l), l.col, lay.height, row, e)
                    });
                    for col in 0..c.gkr_main_width {
                        acc += self.gkr_powers[col as usize]
                            * self.pair(lay.main_ptr, col, lay.height, row, e);
                    }
                    for col in 0..c.gkr_prep_width {
                        acc += self.gkr_powers[(c.gkr_main_width + col) as usize]
                            * self.pair(lay.preprocessed_ptr, col, lay.height, row, e);
                    }
                    sum += acc * self.lagrange[row as usize];
                }
                out.push(sum * self.lambda[c.chip_idx as usize]);
            }
        }
        out
    }

    /// `zerocheck_fused_sequential_bivariate`: 12 partials per tile (node e of tile t at 12 t + e).
    pub fn bivariate_model(&self) -> Vec<EF> {
        assert!(!self.ext, "the bivariate kernels run on the base-field trace only");
        let limit = 1u32 << self.rest_point_dim;
        let mut out = Vec::with_capacity(12 * self.dispatch.len());
        for d in &self.dispatch {
            let c = &self.chunks[d.chunk_id as usize];
            let lay = &self.layouts[c.chip_idx as usize];
            let lambda = self.lambda[c.chip_idx as usize];
            for e in 0..12 {
                let mut sum = EF::zero();
                for q in d.row_offset..d.row_offset + d.n_rows {
                    if q >= limit {
                        continue;
                    }
                    let acc = run_chunk(c, &self.public_values, &self.alphas, |l| {
                        self.quad(Self::base(lay, l), l.col, lay.height, q, e)
                    });
                    sum += acc * (self.lagrange[q as usize] * lambda);
                }
                out.push(sum);
            }
        }
        out
    }
}

/// The chunks' tables flattened into six arrays, and per chunk its offsets into them.
pub struct Flat {
    pub instrs: Vec<DagInstr>,
    pub leaves: Vec<LeafRef>,
    pub consts: Vec<F>,
    pub publics: Vec<u32>,
    pub assert_pos: Vec<u16>,
    pub assert_alphas: Vec<u32>,
    /// (instrs, leaves, consts, publics, asserts) offsets per chunk.
    offsets: Vec<[usize; 5]>,
}

impl Flat {
    pub fn new(chunks: &[Chunk]) -> Flat {
        let mut f = Flat {
            instrs: Vec::new(),
            leaves: Vec::new(),
            consts: Vec::new(),
            publics: Vec::new(),
            assert_pos: Vec::new(),
            assert_alphas: Vec::new(),
            offsets: Vec::new(),
        };
        for c in chunks {
            f.offsets.push([
                f.instrs.len(),
                f.leaves.len(),
                f.consts.len(),
                f.publics.len(),
                f.assert_pos.len(),
            ]);
            f.instrs.extend_from_slice(&c.instrs);
            f.leaves.extend_from_slice(&c.leaves);
            f.consts.extend_from_slice(&c.consts);
            f.publics.extend_from_slice(&c.publics);
            f.assert_pos.extend_from_slice(&c.assert_pos);
            f.assert_alphas.extend_from_slice(&c.assert_alphas);
        }
        f
    }

    /// The `ChunkStatic` table, given the device addresses of the six arrays (same order as the
    /// fields).
    pub fn statics(&self, chunks: &[Chunk], base: [u64; 6]) -> Vec<ChunkStatic> {
        chunks
            .iter()
            .zip(&self.offsets)
            .map(|(c, o)| ChunkStatic {
                instrs: base[0] + 8 * o[0] as u64,
                leaves: base[1] + 8 * o[1] as u64,
                consts: base[2] + 4 * o[2] as u64,
                publics: base[3] + 4 * o[3] as u64,
                assert_pos: base[4] + 2 * o[4] as u64,
                assert_alphas: base[5] + 4 * o[4] as u64,
                n_instrs: c.instrs.len() as u32,
                n_asserts: c.assert_pos.len() as u32,
                chip_idx: c.chip_idx,
                gkr_main_width: c.gkr_main_width,
                gkr_prep_width: c.gkr_prep_width,
                chip_alpha_offset: c.alpha_offset,
                ..Default::default()
            })
            .collect()
    }
}
