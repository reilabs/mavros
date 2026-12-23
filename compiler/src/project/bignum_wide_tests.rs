//! Dishonest provers against `fns::assert_quadratic_zero` of the standard library's wide bignum.
//!
//! The check takes a quotient and carries from the prover, and holds them to an identity over the
//! proving field. What makes the identity say something of the integers is their bounds: the
//! quotient's limbs, its top limb, and one carry in every `CARRY_STRIDE`, and for
//! `fns::modular_product` the limbs of the remainder it hints. Each test compiles a program that
//! asserts `a * b - r == 0` modulo secp256k1's base field, writes hints of its own in place of
//! the prover's, and expects the range check of one bound to refuse them.
//!
//! [`Congruence`] models the prover and the identity, so a forgery can keep the identity whole and
//! leave only the bound in its way.
//!
//! One more test does the same to the slices `ScalarField::from_bignum` takes of a scalar, which
//! `fns::assert_wnaf_slices` ties to it.

use std::collections::BTreeMap;

use mavros_artifacts::{FieldConfig, FieldId, MavrosField};
use num_bigint::BigUint;
use num_traits::{One, Zero};
use tempfile::TempDir;

use crate::{
    compiler::{Field, ssa::hlssa::HLSSA},
    forgery::{Verdict, forge_hint_values, verdict_on_package},
};

/// Asserts `a * b - r == 0` modulo `P`, with `r` from the inputs.
const CHECK: &str = "
use std::mavros::vendor::bignum_wide::fns::{assert_quadratic_zero_wide, from_be_bytes};

global P: u256 = 0xfffffffffffffffffffffffffffffffffffffffffffffffffffffffefffffc2f;

fn main(a: [u8; 32], b: [u8; 32], r: [u8; 32]) {
    let a = from_be_bytes(a);
    let b = from_be_bytes(b);
    let r = from_be_bytes(r);
    assert_quadratic_zero_wide([[a]], [[false]], [[b]], [[false]], [r], [true], P);
}
";

/// The same assertion through `fns::modular_product`, where `r` is one more hint, of limbs, and
/// the modulus is witnessed.
const PRODUCT: &str = "
use std::mavros::vendor::bignum_wide::fns::{from_be_bytes, modular_product};
use std::mavros::vendor::bignum_wide::layout::{CARRY_BITS, CARRY_STRIDE, LIMB_BITS, LIMBS, limbs_of};

fn main(a: [u8; 32], b: [u8; 32], m: [u8; 32]) {
    let _ = modular_product::<LIMB_BITS, CARRY_BITS, CARRY_STRIDE, LIMBS>(
        limbs_of(from_be_bytes(a)),
        limbs_of(from_be_bytes(b)),
        limbs_of(from_be_bytes(m)),
    );
}
";

/// Decomposes a scalar of secp256k1 into the slices a multiplication reads.
const SCALAR: &str = "
use std::mavros::vendor::bigcurve::ScalarField;
use std::mavros::vendor::bignum::BigNum;
use std::mavros::vendor::bignum_wide::Secp256k1_Fr;

fn main(x: [u8; 32]) {
    let _: ScalarField<65> = ScalarField::from_bignum(Secp256k1_Fr::from_be_bytes(x));
}
";

/// The order of secp256k1, which a scalar is below.
const ORDER: &str = "fffffffffffffffffffffffffffffffebaaedce6af48a03bbfd25e8cd0364141";
/// `P` of [`CHECK`].
const MODULUS: &str = "fffffffffffffffffffffffffffffffffffffffffffffffffffffffefffffc2f";
/// The coordinates of twice secp256k1's generator, as two operands below `P`.
const A: &str = "c6047f9441ed7d6d3045406e95c07cd85c778e4b8cef3ca7abac09b95c709ee5";
const B: &str = "1ae168fea63dc339a3c58419466ceaeef7f632653266d0e1236431a950cfe52a";

/// The quotient's top limb is a `u16`, raised by this much.
const TOP_BITS: usize = 16;
const TOP_RAISE: u32 = 256;

/// The limbs `bignum_wide::layout` gives a `u256` on a field, and how it checks the carries.
#[derive(Debug, Clone, Copy)]
struct Layout {
    limbs: usize,
    limb_bits: usize,
    carry_bits: usize,
    carry_stride: usize,
}

impl Layout {
    fn of(field: FieldId) -> Self {
        match field {
            FieldId::Goldilocks => Self {
                limbs: 16,
                limb_bits: 16,
                carry_bits: 30,
                carry_stride: 2,
            },
            FieldId::Bn254 | FieldId::Bls12381 => Self {
                limbs: 4,
                limb_bits: 64,
                carry_bits: 78,
                carry_stride: 2,
            },
        }
    }

    /// Whether the carry out of coefficient `index` is a checked one.
    fn bounds_carry(&self, index: usize) -> bool {
        (index + 1) % self.carry_stride == 0
    }
}

/// What the prover writes for one check, as `fns::quadratic_hint` returns it: the quotient's
/// limbs and top limb, the checked carries raised by half their range, and the other carries.
#[derive(Debug, Clone)]
struct Hints {
    limbs: Vec<Field>,
    top: Field,
    bounded: Vec<Field>,
    others: Vec<Field>,
}

/// `a * b - r == 0` modulo `modulus`, as `fns::assert_quadratic_zero` holds it on a field.
#[derive(Debug, Clone)]
struct Congruence {
    field: FieldConfig,
    layout: Layout,
    a: BigUint,
    b: BigUint,
    r: BigUint,
    modulus: BigUint,
}

fn hex(digits: &str) -> BigUint {
    BigUint::parse_bytes(digits.as_bytes(), 16).unwrap()
}

/// `value` as 32 big-endian bytes.
fn be_bytes(value: &BigUint) -> Vec<u8> {
    let bytes = value.to_bytes_be();
    [vec![0; 32 - bytes.len()], bytes].concat()
}

/// The package of `program` with `inputs` for its `Prover.toml`.
fn package(program: &str, inputs: &str) -> TempDir {
    let dir = TempDir::new().unwrap();
    std::fs::create_dir(dir.path().join("src")).unwrap();
    std::fs::write(
        dir.path().join("Nargo.toml"),
        "[package]\nname = \"forged\"\ntype = \"bin\"\nauthors = [\"\"]\n\n[dependencies]\n",
    )
    .unwrap();
    std::fs::write(dir.path().join("src/main.nr"), program).unwrap();
    std::fs::write(dir.path().join("Prover.toml"), inputs).unwrap();
    dir
}

/// The integer with these 64-bit limbs, least significant first.
fn integer_of_limbs(limbs: &[u64]) -> BigUint {
    limbs
        .iter()
        .rev()
        .fold(BigUint::zero(), |sum, limb| (sum << 64) + limb)
}

/// `value` reduced into the proving field.
fn element(field: FieldConfig, value: &BigUint) -> Field {
    let reduced = value % integer_of_limbs(field.modulus_limbs());
    let shift = field.constant(1u128 << 64);
    reduced
        .iter_u64_digits()
        .rev()
        .fold(field.zero(), |sum, digit| {
            sum * shift + field.constant(digit)
        })
}

/// The integer below the proving field's modulus that `value` stands for.
fn integer(value: Field) -> BigUint {
    integer_of_limbs(&value.canonical_limbs())
}

impl Congruence {
    /// The congruence of [`CHECK`] on `F`, true for `r_offset == 0`.
    fn new<F: MavrosField>(r_offset: u32) -> Self {
        let (a, b, modulus) = (hex(A), hex(B), hex(MODULUS));
        let r = &a * &b % &modulus + r_offset;
        Self {
            field: F::CONFIG,
            layout: Layout::of(F::ID),
            a,
            b,
            r,
            modulus,
        }
    }

    /// The package of `program`, [`CHECK`] or [`PRODUCT`], with this congruence as its inputs.
    fn package(&self, program: &str) -> TempDir {
        let third = if program == CHECK {
            format!("r = {:?}", be_bytes(&self.r))
        } else {
            format!("m = {:?}", be_bytes(&self.modulus))
        };
        package(
            program,
            &format!(
                "a = {:?}\nb = {:?}\n{third}\n",
                be_bytes(&self.a),
                be_bytes(&self.b)
            ),
        )
    }

    /// 2^bits in the proving field.
    fn power_of_two(&self, bits: usize) -> Field {
        element(self.field, &(BigUint::one() << bits))
    }

    /// The limbs of `value`, least significant first, in the proving field.
    fn limbs_of(&self, value: &BigUint) -> Vec<Field> {
        let mask = (BigUint::one() << self.layout.limb_bits) - 1u32;
        (0..self.layout.limbs)
            .map(|k| {
                element(
                    self.field,
                    &((value >> (k * self.layout.limb_bits)) & &mask),
                )
            })
            .collect()
    }

    /// The quotient `raised` by 2^(limbs' bits + 8) as the prover writes it: its limbs and its
    /// top limb.
    fn quotient_of(&self, raised: &BigUint) -> (Vec<Field>, Field) {
        let top = raised >> (self.layout.limbs * self.layout.limb_bits);
        (self.limbs_of(raised), element(self.field, &top))
    }

    /// What the quotient is raised by.
    fn quotient_raise(&self) -> BigUint {
        BigUint::one() << (self.layout.limbs * self.layout.limb_bits + 8)
    }

    /// The carries a quotient leaves, in the proving field, and what is left of the identity's
    /// last coefficient, which is zero where the identity holds.
    fn carries_of(&self, limbs: &[Field], top: Field) -> (Vec<Field>, Field) {
        self.carries_with(&self.limbs_of(&self.r), limbs, top)
    }

    /// [`Self::carries_of`], with `r` as these limbs.
    ///
    /// The expression less the quotient times the modulus is a polynomial `F` in the limbs, and
    /// the identity is `F == (2^limb_bits - X) * H` for the carries `H`.
    fn carries_with(&self, r: &[Field], limbs: &[Field], top: Field) -> (Vec<Field>, Field) {
        let count = self.layout.limbs;
        let (a, b, modulus) = (
            self.limbs_of(&self.a),
            self.limbs_of(&self.b),
            self.limbs_of(&self.modulus),
        );
        let mut quotient = limbs.to_vec();
        quotient.push(top - self.field.constant(TOP_RAISE));

        let mut coefficients = vec![self.field.zero(); 2 * count];
        for j in 0..count {
            coefficients[j] = coefficients[j] - r[j];
            for k in 0..count {
                coefficients[j + k] = coefficients[j + k] + a[j] * b[k];
            }
        }
        for (j, limb) in quotient.iter().enumerate() {
            for k in 0..count {
                coefficients[j + k] = coefficients[j + k] - *limb * modulus[k];
            }
        }

        let base = self.power_of_two(self.layout.limb_bits).inverse().unwrap();
        let mut carry = self.field.zero();
        let mut carries = Vec::new();
        for coefficient in &coefficients[..2 * count - 1] {
            carry = (*coefficient + carry) * base;
            carries.push(carry);
        }
        (carries, coefficients[2 * count - 1] + carry)
    }

    /// The hints of a quotient with its `carries`, the checked ones raised as they are written.
    fn hints(&self, limbs: Vec<Field>, top: Field, carries: &[Field]) -> Hints {
        let raise = self.power_of_two(self.layout.carry_bits - 1);
        let (bounded, others): (Vec<_>, Vec<_>) = carries
            .iter()
            .enumerate()
            .partition(|(index, _)| self.layout.bounds_carry(*index));
        Hints {
            limbs,
            top,
            bounded: bounded
                .into_iter()
                .map(|(_, carry)| *carry + raise)
                .collect(),
            others: others.into_iter().map(|(_, carry)| *carry).collect(),
        }
    }

    /// The hints of the quotient `raised`, with the carries the identity needs of it.
    ///
    /// # Panics
    ///
    /// If no carries keep the identity, which is where the quotient times the modulus is not the
    /// expression in the proving field.
    fn hints_keeping_the_identity(&self, limbs: Vec<Field>, top: Field) -> Hints {
        let (carries, left) = self.carries_of(&limbs, top);
        assert!(left.is_zero(), "the quotient breaks the identity");
        self.hints(limbs, top, &carries)
    }

    /// What `fns::quadratic_hint` returns: the quotient of the expression by the modulus, rounded
    /// down and raised, with its carries. It cuts a checked carry to its bits, which changes
    /// nothing where the congruence holds.
    fn honest(&self) -> Hints {
        let raised =
            (&self.modulus * self.quotient_raise() + &self.a * &self.b - &self.r) / &self.modulus;
        let (limbs, top) = self.quotient_of(&raised);
        let (carries, _) = self.carries_of(&limbs, top);
        let mut hints = self.hints(limbs, top, &carries);
        let mask = (BigUint::one() << self.layout.carry_bits) - 1u32;
        for carry in &mut hints.bounded {
            *carry = element(self.field, &(integer(*carry) & &mask));
        }
        hints
    }

    /// Whether `value`, as written, is within `bits` bits.
    fn fits(&self, value: Field, bits: usize) -> bool {
        integer(value) < BigUint::one() << bits
    }

    /// Writes `forged` where the prover writes `self.honest()`, and `remainder` where it writes
    /// the limbs of `r`, which only [`PRODUCT`] hints.
    ///
    /// The limbs of the quotient and of `r` are hints of one type, and the quotient's top limb is
    /// one more where a limb has its bits.
    fn forge(&self, ssa: &mut HLSSA, forged: &Hints, remainder: Option<&[Field]>) {
        let honest = self.honest();
        let pairs = |honest: &[Field], forged: &[Field]| -> Vec<(Field, Field)> {
            honest.iter().copied().zip(forged.iter().copied()).collect()
        };
        let mut limbs = pairs(&honest.limbs, &forged.limbs);
        if let Some(remainder) = remainder {
            limbs.extend(pairs(&self.limbs_of(&self.r), remainder));
        }
        let top = (honest.top, forged.top);
        if self.layout.limb_bits == TOP_BITS {
            limbs.push(top);
        } else {
            assert_eq!(forge_hint_values(ssa, Some(TOP_BITS), &[top]), 1);
        }
        assert_eq!(
            forge_hint_values(ssa, Some(self.layout.limb_bits), &limbs),
            1
        );
        let bounded = pairs(&honest.bounded, &forged.bounded);
        assert_eq!(
            forge_hint_values(ssa, Some(self.layout.carry_bits), &bounded),
            1
        );
        let others = pairs(&honest.others, &forged.others);
        assert_eq!(forge_hint_values(ssa, None, &others), 1);
    }

    /// The verdict on [`CHECK`] for this congruence with `forged` for hints, or with the prover's
    /// own.
    fn verdict<F: MavrosField>(&self, forged: Option<&Hints>) -> Verdict {
        let package = self.package(CHECK);
        verdict_on_package::<F>(package.path(), |ssa| {
            if let Some(forged) = forged {
                self.forge(ssa, forged, None);
            }
        })
    }

    /// The verdict on [`PRODUCT`] for this congruence with `forged` for the check's hints and
    /// `remainder` for the limbs of `r`.
    fn product_verdict<F: MavrosField>(&self, forged: &Hints, remainder: &[Field]) -> Verdict {
        let package = self.package(PRODUCT);
        verdict_on_package::<F>(package.path(), |ssa| {
            self.forge(ssa, forged, Some(remainder));
        })
    }
}

/// The model is the prover: its hints, written over the prover's, are accepted. Every forgery
/// below is one change to these.
#[test]
fn the_modelled_hints_are_the_honest_ones() {
    mavros_artifacts::for_each_field!(|F| {
        let congruence = Congruence::new::<F>(0);
        assert_eq!(
            congruence.verdict::<F>(None),
            Verdict::Accepted,
            "{:?}",
            F::ID
        );
        let honest = congruence.honest();
        assert_eq!(
            congruence.verdict::<F>(Some(&honest)),
            Verdict::Accepted,
            "{:?}",
            F::ID
        );
    });
}

/// The same quotient with 2^limb_bits moved from its lowest limb into the next one. The identity
/// holds with every carry moved by the modulus' limb, all within their bits, so only the bound of
/// the limb refuses a limb below zero.
#[test]
fn a_quotient_limb_out_of_its_bits_is_refused_by_its_range_check() {
    mavros_artifacts::for_each_field!(|F| {
        let congruence = Congruence::new::<F>(0);
        let layout = congruence.layout;
        let honest = congruence.honest();

        let mut limbs = honest.limbs.clone();
        limbs[0] = limbs[0] - congruence.power_of_two(layout.limb_bits);
        limbs[1] = limbs[1] + congruence.field.one();
        let forged = congruence.hints_keeping_the_identity(limbs, honest.top);

        assert!(!congruence.fits(forged.limbs[0], layout.limb_bits));
        assert!(congruence.fits(forged.limbs[1], layout.limb_bits));
        for carry in &forged.bounded {
            assert!(congruence.fits(*carry, layout.carry_bits));
        }
        assert_eq!(
            congruence.verdict::<F>(Some(&forged)),
            Verdict::RangeCheck(layout.limb_bits),
            "{:?}",
            F::ID
        );
    });
}

/// A top limb of 2^16 more, which nothing else can make up for: a quotient that keeps the
/// identity with such a top limb has a limb or a carry out of its bits too.
#[test]
fn a_quotient_top_limb_out_of_its_bits_is_refused_by_its_range_check() {
    mavros_artifacts::for_each_field!(|F| {
        let congruence = Congruence::new::<F>(0);
        let mut forged = congruence.honest();
        forged.top = forged.top + congruence.power_of_two(TOP_BITS);

        assert_eq!(
            congruence.verdict::<F>(Some(&forged)),
            Verdict::RangeCheck(TOP_BITS),
            "{:?}",
            F::ID
        );
    });
}

/// A congruence that does not hold, `a * b - r - 1`, with the quotient that makes it hold in the
/// proving field: the expression over the modulus there, in limbs of their bits. The identity
/// holds with the carries that quotient needs, and only the bound of a carry refuses the proof.
#[test]
fn a_false_congruence_is_refused_by_a_carry_range_check() {
    mavros_artifacts::for_each_field!(|F| {
        let congruence = Congruence::new::<F>(1);
        let (field, layout) = (congruence.field, congruence.layout);

        // The prover's own hints break a constraint, and so do the model's, which shows that the
        // model gives the hints this program writes: a forgery is keyed by them.
        assert_eq!(
            congruence.verdict::<F>(None),
            Verdict::Constraint,
            "{:?}",
            F::ID
        );
        let honest = congruence.honest();
        assert_eq!(
            congruence.verdict::<F>(Some(&honest)),
            Verdict::Constraint,
            "{:?}",
            F::ID
        );

        let expression =
            element(field, &(&congruence.a * &congruence.b)) - element(field, &congruence.r);
        let quotient = expression * element(field, &congruence.modulus).inverse().unwrap();
        let raised = integer(quotient) + congruence.quotient_raise();
        let (limbs, top) = congruence.quotient_of(&raised);
        let forged = congruence.hints_keeping_the_identity(limbs, top);

        assert!(congruence.fits(forged.top, TOP_BITS));
        assert!(
            forged
                .bounded
                .iter()
                .any(|carry| !congruence.fits(*carry, layout.carry_bits))
        );
        assert_eq!(
            congruence.verdict::<F>(Some(&forged)),
            Verdict::RangeCheck(layout.carry_bits),
            "{:?}",
            F::ID
        );
    });
}

/// `fns::modular_product` takes the product's remainder from the prover as limbs. The same
/// remainder with 2^limb_bits moved from its lowest limb into the next one keeps the identity with
/// the first carry one more, so only the bound of the limb refuses a limb below zero.
#[test]
fn a_product_remainder_limb_out_of_its_bits_is_refused_by_its_range_check() {
    mavros_artifacts::for_each_field!(|F| {
        let congruence = Congruence::new::<F>(0);
        let layout = congruence.layout;
        let honest = congruence.honest();
        let remainder = congruence.limbs_of(&congruence.r);
        assert_eq!(
            congruence.product_verdict::<F>(&honest, &remainder),
            Verdict::Accepted,
            "{:?}",
            F::ID
        );

        let mut moved = remainder.clone();
        moved[0] = moved[0] - congruence.power_of_two(layout.limb_bits);
        moved[1] = moved[1] + congruence.field.one();
        let (carries, left) = congruence.carries_with(&moved, &honest.limbs, honest.top);
        assert!(left.is_zero());
        let forged = congruence.hints(honest.limbs.clone(), honest.top, &carries);

        assert!(!congruence.fits(moved[0], layout.limb_bits));
        assert!(congruence.fits(moved[1], layout.limb_bits));
        for carry in &forged.bounded {
            assert!(congruence.fits(*carry, layout.carry_bits));
        }
        assert_eq!(
            congruence.product_verdict::<F>(&forged, &moved),
            Verdict::RangeCheck(layout.limb_bits),
            "{:?}",
            F::ID
        );
    });
}

/// `ScalarField::from_bignum` takes a scalar's slices from the prover as bytes, and holds each to
/// four bits before `fns::assert_wnaf_slices` ties them to the scalar. With 16 moved from one
/// slice into the next the slices stand for the same scalar, so only the bound of a slice refuses
/// them.
#[test]
fn a_scalar_slice_out_of_its_bits_is_refused_by_its_range_check() {
    // The slices, most significant first. A hint is told from the others by its value alone, so
    // the two to change hold values no other slice has. The top slice of a scalar is always 8.
    let mut slices = [3u8; 65];
    slices[0] = 8;
    slices[20] = 5;
    slices[21] = 11;
    let mut moved = slices;
    moved[20] -= 1;
    moved[21] += 16;

    // `assert_wnaf_slices` holds twice the integer with the slices for digits to the scalar plus
    // 16^65 - 1, and one more for an even scalar. It gathers the digits 16 at a time in a `u64`,
    // which the moved ones must not overflow on the way.
    let integer = |slices: &[u8; 65]| {
        let mut chunk = 0u128;
        for (i, slice) in slices.iter().enumerate() {
            chunk = chunk * 16 + u128::from(*slice);
            assert!(chunk <= u128::from(u64::MAX), "the slices overflow a chunk");
            if (64 - i) % 16 == 0 {
                chunk = 0;
            }
        }
        slices
            .iter()
            .fold(BigUint::zero(), |sum, slice| sum * 16u32 + *slice)
    };
    assert_eq!(integer(&moved), integer(&slices));
    let scalar: BigUint = integer(&slices) * 2u32 - ((BigUint::one() << 260) - 1u32);
    assert!(scalar.bit(0) && scalar < hex(ORDER));

    // What to write for each value the prover writes.
    let pairs = |field: FieldConfig, forged: &[u8; 65]| -> Vec<(Field, Field)> {
        let mut written = BTreeMap::new();
        for (honest, forged) in slices.iter().zip(forged) {
            assert_eq!(written.insert(*honest, *forged).unwrap_or(*forged), *forged);
        }
        written
            .into_iter()
            .map(|(honest, forged)| (field.constant(honest), field.constant(forged)))
            .collect()
    };
    let package = package(SCALAR, &format!("x = {:?}\n", be_bytes(&scalar)));
    mavros_artifacts::for_each_field!(|F| {
        let verdict = |forged: &[u8; 65]| {
            verdict_on_package::<F>(package.path(), |ssa| {
                assert_eq!(
                    forge_hint_values(ssa, Some(8), &pairs(F::CONFIG, forged)),
                    1
                );
            })
        };
        // The slices are the prover's: written over its own, they are accepted.
        assert_eq!(verdict(&slices), Verdict::Accepted, "{:?}", F::ID);
        assert_eq!(verdict(&moved), Verdict::RangeCheck(4), "{:?}", F::ID);
    });
}
