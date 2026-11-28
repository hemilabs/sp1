//! Host-side BN254 arithmetic for the Metal MSM (item B2, `docs/metal-port/notes/B2.md`): the
//! last steps of an MSM, which risc0's prover also runs on the CPU (its `combine_windows`, done
//! there with ark-bn254): the Horner sum of the window sums, `sum_w 2^(c w) S_w`, and the
//! conversion of the result to affine coordinates. It also converts sampled scalars out of
//! Montgomery form for the dense-scalar heuristic of the Groth16 hooks.
//!
//! Elements are 4 x u64 little-endian limbs in Montgomery form (R = 2^256), fully reduced: the
//! layout of gnark-crypto's `fp.Element` / `fr.Element` and of the MSL headers
//! (`metal/include/bn254/bn254.h`, 8 x u32 limbs of the same bytes). Fp2 is `c0 + c1 u`,
//! `u^2 = -1`. Points are Xyzz (`x = X/ZZ`, `y = Y/ZZZ`, `ZZ = 0` is infinity), with the
//! formulas of `bn254.h` (`dbl-2008-s-1`, `add-2008-s`); affine infinity is (0, 0).
//!
//! The constants derived from the modulus (`-p^-1 mod 2^64`, R mod p, R^2 mod p) are computed,
//! not written out. No crate beyond `std` (the item's rule: no new external crate).

/// A BN254 prime field modulus and its Montgomery constants.
#[derive(Debug)]
pub struct Modulus {
    /// The modulus, little-endian limbs.
    pub p: [u64; 4],
    /// `-p^-1 mod 2^64`.
    inv: u64,
    /// `R mod p` (the Montgomery form of 1).
    one: [u64; 4],
    /// `R^2 mod p`.
    r2: [u64; 4],
}

/// `-p0^-1 mod 2^64` by Newton's iteration (p0 odd).
const fn neg_inv(p0: u64) -> u64 {
    let mut x: u64 = 1;
    let mut i = 0;
    while i < 7 {
        x = x.wrapping_mul(2u64.wrapping_sub(p0.wrapping_mul(x)));
        i += 1;
    }
    x.wrapping_neg()
}

const fn geq(a: &[u64; 4], b: &[u64; 4]) -> bool {
    let mut i = 4;
    while i > 0 {
        i -= 1;
        if a[i] != b[i] {
            return a[i] > b[i];
        }
    }
    true
}

const fn sub_raw(a: &[u64; 4], b: &[u64; 4]) -> ([u64; 4], bool) {
    let mut r = [0u64; 4];
    let mut borrow = false;
    let mut i = 0;
    while i < 4 {
        let (d, b1) = a[i].overflowing_sub(b[i]);
        let (d, b2) = d.overflowing_sub(borrow as u64);
        r[i] = d;
        borrow = b1 || b2;
        i += 1;
    }
    (r, borrow)
}

const fn add_raw(a: &[u64; 4], b: &[u64; 4]) -> ([u64; 4], bool) {
    let mut r = [0u64; 4];
    let mut carry = false;
    let mut i = 0;
    while i < 4 {
        let (s, c1) = a[i].overflowing_add(b[i]);
        let (s, c2) = s.overflowing_add(carry as u64);
        r[i] = s;
        carry = c1 || c2;
        i += 1;
    }
    (r, carry)
}

/// `a + b mod p` for `a, b < p`.
const fn add_mod(a: &[u64; 4], b: &[u64; 4], p: &[u64; 4]) -> [u64; 4] {
    let (s, carry) = add_raw(a, b);
    if carry || geq(&s, p) {
        sub_raw(&s, p).0
    } else {
        s
    }
}

/// `2^k mod p` (k doublings of 1).
const fn pow2_mod(k: u32, p: &[u64; 4]) -> [u64; 4] {
    let mut x = [1u64, 0, 0, 0];
    let mut i = 0;
    while i < k {
        x = add_mod(&x, &x, p);
        i += 1;
    }
    x
}

impl Modulus {
    const fn new(p: [u64; 4]) -> Self {
        Self { p, inv: neg_inv(p[0]), one: pow2_mod(256, &p), r2: pow2_mod(512, &p) }
    }

    /// Montgomery product `a b R^-1 mod p` (CIOS) for `a, b < p`.
    pub fn mul(&self, a: &[u64; 4], b: &[u64; 4]) -> [u64; 4] {
        let p = &self.p;
        let mut t = [0u64; 6];
        for &bi in b {
            let mut c: u128 = 0;
            for j in 0..4 {
                let s = t[j] as u128 + a[j] as u128 * bi as u128 + c;
                t[j] = s as u64;
                c = s >> 64;
            }
            let s = t[4] as u128 + c;
            t[4] = s as u64;
            t[5] = (s >> 64) as u64;
            let m = t[0].wrapping_mul(self.inv);
            let s = t[0] as u128 + m as u128 * p[0] as u128;
            let mut c = s >> 64;
            for j in 1..4 {
                let s = t[j] as u128 + m as u128 * p[j] as u128 + c;
                t[j - 1] = s as u64;
                c = s >> 64;
            }
            let s = t[4] as u128 + c;
            t[3] = s as u64;
            t[4] = t[5] + (s >> 64) as u64;
        }
        let r = [t[0], t[1], t[2], t[3]];
        if t[4] != 0 || geq(&r, p) {
            sub_raw(&r, p).0
        } else {
            r
        }
    }

    pub fn add(&self, a: &[u64; 4], b: &[u64; 4]) -> [u64; 4] {
        add_mod(a, b, &self.p)
    }

    pub fn sub(&self, a: &[u64; 4], b: &[u64; 4]) -> [u64; 4] {
        let (d, borrow) = sub_raw(a, b);
        if borrow {
            add_raw(&d, &self.p).0
        } else {
            d
        }
    }

    pub fn one(&self) -> [u64; 4] {
        self.one
    }

    /// The Montgomery form of `a mod p` for any 256-bit `a`.
    pub fn to_mont(&self, a: &[u64; 4]) -> [u64; 4] {
        let mut x = *a;
        while geq(&x, &self.p) {
            x = sub_raw(&x, &self.p).0;
        }
        self.mul(&x, &self.r2)
    }

    /// The canonical value of a Montgomery-form element (any 256-bit input: `a R^-1 mod p`).
    pub fn from_mont(&self, a: &[u64; 4]) -> [u64; 4] {
        let mut x = *a;
        while geq(&x, &self.p) {
            x = sub_raw(&x, &self.p).0;
        }
        self.mul(&x, &[1, 0, 0, 0])
    }

    /// `a^-1` (Fermat), 0 for 0.
    pub fn inv(&self, a: &[u64; 4]) -> [u64; 4] {
        let e = sub_raw(&self.p, &[2, 0, 0, 0]).0;
        let mut r = self.one;
        for i in (0..256).rev() {
            r = self.mul(&r, &r);
            if (e[i / 64] >> (i % 64)) & 1 == 1 {
                r = self.mul(&r, a);
            }
        }
        r
    }
}

/// The base field modulus q.
pub static FP: Modulus = Modulus::new([
    0x3c20_8c16_d87c_fd47,
    0x9781_6a91_6871_ca8d,
    0xb850_45b6_8181_585d,
    0x3064_4e72_e131_a029,
]);

/// The scalar field modulus r.
pub static FR: Modulus = Modulus::new([
    0x43e1_f593_f000_0001,
    0x2833_e848_79b9_7091,
    0xb850_45b6_8181_585d,
    0x3064_4e72_e131_a029,
]);

/// The canonical value of the Montgomery-form scalar `words` (8 x u32 LE).
pub fn fr_from_mont_words(words: &[u32]) -> [u64; 4] {
    FR.from_mont(&limbs_of(words))
}

/// 4 u64 limbs from 8 u32 words.
pub fn limbs_of(w: &[u32]) -> [u64; 4] {
    std::array::from_fn(|i| w[2 * i] as u64 | (w[2 * i + 1] as u64) << 32)
}

fn push_words(l: &[u64; 4], out: &mut Vec<u32>) {
    for &x in l {
        out.push(x as u32);
        out.push((x >> 32) as u32);
    }
}

/// A field the host point arithmetic runs over (Fp for G1, Fp2 for G2).
pub trait HostField: Copy + PartialEq + std::fmt::Debug {
    /// u32 words of one element.
    const WORDS: usize;
    fn zero() -> Self;
    fn one() -> Self;
    fn add(&self, o: &Self) -> Self;
    fn sub(&self, o: &Self) -> Self;
    fn mul(&self, o: &Self) -> Self;
    fn inv(&self) -> Self;
    fn is_zero(&self) -> bool;
    fn from_words(w: &[u32]) -> Self;
    fn push_words(&self, out: &mut Vec<u32>);
    fn sqr(&self) -> Self {
        self.mul(self)
    }
    fn dbl(&self) -> Self {
        self.add(self)
    }
    fn neg(&self) -> Self {
        Self::zero().sub(self)
    }
}

/// An element of Fp (Montgomery form).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fp(pub [u64; 4]);

impl HostField for Fp {
    const WORDS: usize = 8;
    fn zero() -> Self {
        Fp([0; 4])
    }
    fn one() -> Self {
        Fp(FP.one())
    }
    fn add(&self, o: &Self) -> Self {
        Fp(FP.add(&self.0, &o.0))
    }
    fn sub(&self, o: &Self) -> Self {
        Fp(FP.sub(&self.0, &o.0))
    }
    fn mul(&self, o: &Self) -> Self {
        Fp(FP.mul(&self.0, &o.0))
    }
    fn inv(&self) -> Self {
        Fp(FP.inv(&self.0))
    }
    fn is_zero(&self) -> bool {
        self.0 == [0; 4]
    }
    fn from_words(w: &[u32]) -> Self {
        Fp(limbs_of(w))
    }
    fn push_words(&self, out: &mut Vec<u32>) {
        push_words(&self.0, out)
    }
}

/// An element `c0 + c1 u` of Fp2.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fp2(pub Fp, pub Fp);

impl HostField for Fp2 {
    const WORDS: usize = 16;
    fn zero() -> Self {
        Fp2(Fp::zero(), Fp::zero())
    }
    fn one() -> Self {
        Fp2(Fp::one(), Fp::zero())
    }
    fn add(&self, o: &Self) -> Self {
        Fp2(self.0.add(&o.0), self.1.add(&o.1))
    }
    fn sub(&self, o: &Self) -> Self {
        Fp2(self.0.sub(&o.0), self.1.sub(&o.1))
    }
    fn mul(&self, o: &Self) -> Self {
        let a0b0 = self.0.mul(&o.0);
        let a1b1 = self.1.mul(&o.1);
        let cross = self.0.mul(&o.1).add(&self.1.mul(&o.0));
        Fp2(a0b0.sub(&a1b1), cross)
    }
    fn inv(&self) -> Self {
        let t = self.0.sqr().add(&self.1.sqr()).inv();
        Fp2(self.0.mul(&t), self.1.mul(&t).neg())
    }
    fn is_zero(&self) -> bool {
        self.0.is_zero() && self.1.is_zero()
    }
    fn from_words(w: &[u32]) -> Self {
        Fp2(Fp::from_words(&w[..8]), Fp::from_words(&w[8..16]))
    }
    fn push_words(&self, out: &mut Vec<u32>) {
        self.0.push_words(out);
        self.1.push_words(out);
    }
}

/// A point in Xyzz coordinates (`bn254::Xyzz` of the MSL headers).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Xyzz<F> {
    pub x: F,
    pub y: F,
    pub zz: F,
    pub zzz: F,
}

impl<F: HostField> Xyzz<F> {
    pub fn inf() -> Self {
        Self { x: F::zero(), y: F::zero(), zz: F::zero(), zzz: F::zero() }
    }

    pub fn is_inf(&self) -> bool {
        self.zz.is_zero()
    }

    /// The point of `4 * F::WORDS` u32 words (X, Y, ZZ, ZZZ), as the kernels write it.
    pub fn from_words(w: &[u32]) -> Self {
        let k = F::WORDS;
        Self {
            x: F::from_words(&w[..k]),
            y: F::from_words(&w[k..2 * k]),
            zz: F::from_words(&w[2 * k..3 * k]),
            zzz: F::from_words(&w[3 * k..4 * k]),
        }
    }

    /// The affine point (x, y); infinity is (0, 0).
    pub fn from_affine(x: F, y: F) -> Self {
        if x.is_zero() && y.is_zero() {
            return Self::inf();
        }
        Self { x, y, zz: F::one(), zzz: F::one() }
    }

    /// 2 * self (dbl-2008-s-1, a = 0).
    pub fn dbl(&self) -> Self {
        if self.is_inf() || self.y.is_zero() {
            return Self::inf();
        }
        let u = self.y.dbl();
        let v = u.sqr();
        let w = u.mul(&v);
        let s = self.x.mul(&v);
        let x2 = self.x.sqr();
        let m = x2.dbl().add(&x2);
        let x3 = m.sqr().sub(&s.dbl());
        let y3 = m.mul(&s.sub(&x3)).sub(&w.mul(&self.y));
        Self { x: x3, y: y3, zz: v.mul(&self.zz), zzz: w.mul(&self.zzz) }
    }

    /// self + q (add-2008-s).
    pub fn add(&self, q: &Self) -> Self {
        if q.is_inf() {
            return *self;
        }
        if self.is_inf() {
            return *q;
        }
        let u1 = self.x.mul(&q.zz);
        let u2 = q.x.mul(&self.zz);
        let s1 = self.y.mul(&q.zzz);
        let s2 = q.y.mul(&self.zzz);
        let p = u2.sub(&u1);
        let r = s2.sub(&s1);
        if p.is_zero() {
            if r.is_zero() {
                return self.dbl();
            }
            return Self::inf();
        }
        let pp = p.sqr();
        let ppp = p.mul(&pp);
        let qq = u1.mul(&pp);
        let x3 = r.sqr().sub(&ppp).sub(&qq.dbl());
        let y3 = r.mul(&qq.sub(&x3)).sub(&s1.mul(&ppp));
        Self { x: x3, y: y3, zz: self.zz.mul(&q.zz).mul(&pp), zzz: self.zzz.mul(&q.zzz).mul(&ppp) }
    }

    /// The affine coordinates (x, y); infinity is (0, 0).
    pub fn to_affine(&self) -> (F, F) {
        if self.is_inf() {
            return (F::zero(), F::zero());
        }
        let t = self.zz.mul(&self.zzz).inv();
        (self.x.mul(&t.mul(&self.zzz)), self.y.mul(&t.mul(&self.zz)))
    }

    /// The affine point as u32 words (x then y), gnark's G1Affine / G2Affine in memory.
    pub fn affine_words(&self) -> Vec<u32> {
        let (x, y) = self.to_affine();
        let mut out = Vec::with_capacity(2 * F::WORDS);
        x.push_words(&mut out);
        y.push_words(&mut out);
        out
    }
}

/// `sum_w 2^(c w) S_w` for the window sums `wsum` (one Xyzz per window, lowest first), by Horner
/// from the top window: the host step of risc0's MSM (`combine_windows`).
pub fn combine_windows<F: HostField>(wsum: &[u32], c: u32) -> Xyzz<F> {
    let mut r = Xyzz::<F>::inf();
    for win in wsum.chunks_exact(4 * F::WORDS).rev() {
        for _ in 0..c {
            r = r.dbl();
        }
        r = r.add(&Xyzz::from_words(win));
    }
    r
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constants_are_consistent() {
        for m in [&FP, &FR] {
            assert_eq!(m.p[0].wrapping_mul(m.inv), u64::MAX, "-p^-1");
            // to_mont(1) = R mod p, from_mont(one) = 1, and R^2 R^-1 = R.
            assert_eq!(m.to_mont(&[1, 0, 0, 0]), m.one);
            assert_eq!(m.from_mont(&m.one), [1, 0, 0, 0]);
            let a = m.to_mont(&[12345, 678, 9, 1]);
            assert_eq!(m.mul(&a, &m.inv(&a)), m.one);
            assert_eq!(m.from_mont(&a), [12345, 678, 9, 1]);
        }
    }

    #[test]
    fn generator_doubling_matches_addition() {
        // G1 generator (1, 2): 2G by dbl and by G + G, 3G = 2G + G, and the curve equation.
        let g = Xyzz::from_affine(Fp(FP.to_mont(&[1, 0, 0, 0])), Fp(FP.to_mont(&[2, 0, 0, 0])));
        let d = g.dbl();
        assert_eq!(d.to_affine(), g.add(&g).to_affine());
        let t = d.add(&g);
        let (x, y) = t.to_affine();
        let three = Fp(FP.to_mont(&[3, 0, 0, 0]));
        assert_eq!(y.sqr(), x.sqr().mul(&x).add(&three));
        assert!(g.add(&Xyzz::from_affine(g.x, g.y.neg())).is_inf());
    }
}
