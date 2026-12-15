mod common;

use mavros_artifacts::{Bls12_381, Bn254, Goldilocks, MavrosField};

/// `u8`, `u16` and `u32` windows of the witnessed element `f = x + y`, and a `u16` window of the
/// `u32` one.
const WINDOWS_OF_ONE_ELEMENT: &str = "use std::convert::UnsafeFrom;
    fn main(x: u32, y: u32) -> pub (u8, u16, u32, u16) {
        let f = Field::from(x) + Field::from(y);
        (
            u8::unsafe_from(f), u16::unsafe_from(f), u32::unsafe_from(f),
            (u32::unsafe_from(f) >> 16) as u16,
        )
    }";

/// Several windows of one witnessed element are taken from one decomposition of it. Each still
/// reads the bits it names, constrained and unconstrained, on every field.
fn several_windows_of_one_element_each_read_their_bits<F: MavrosField>() {
    for (x, y) in [
        (0u64, 0u64),
        (0x1234_5678, 0x9abc_def0),
        (u32::MAX.into(), u32::MAX.into()),
        (0xff, 1),
    ] {
        let sum = x + y;
        let inputs = format!(
            "x = {x}\ny = {y}\nreturn = [{}, {}, {}, {}]",
            sum & 0xff,
            sum & 0xffff,
            sum & 0xffff_ffff,
            (sum & 0xffff_ffff) >> 16
        );
        common::check::<F>(WINDOWS_OF_ONE_ELEMENT, &inputs);
    }
}

#[test]
fn several_windows_of_one_element_each_read_their_bits_on_bn254() {
    several_windows_of_one_element_each_read_their_bits::<Bn254>();
}

#[test]
fn several_windows_of_one_element_each_read_their_bits_on_goldilocks() {
    several_windows_of_one_element_each_read_their_bits::<Goldilocks>();
}

#[test]
fn several_windows_of_one_element_each_read_their_bits_on_bls12_381() {
    several_windows_of_one_element_each_read_their_bits::<Bls12_381>();
}

/// The same windows of three different elements pay for three decompositions, and so for more
/// rows than the windows of one element, which share one.
fn the_windows_of_one_element_share_a_decomposition<F: MavrosField>() {
    let apart = "use std::convert::UnsafeFrom;
        fn main(x: u32, y: u32) -> pub (u8, u16, u32) {
            let f = Field::from(x) + Field::from(y);
            (u8::unsafe_from(f), u16::unsafe_from(f + 1), u32::unsafe_from(f + 2))
        }";
    let together = "use std::convert::UnsafeFrom;
        fn main(x: u32, y: u32) -> pub (u8, u16, u32) {
            let f = Field::from(x) + Field::from(y);
            (u8::unsafe_from(f), u16::unsafe_from(f), u32::unsafe_from(f))
        }";
    let rows = |source| common::compile::<F>(source).r1cs.constraints.len();
    let (apart, together) = (rows(apart), rows(together));
    assert!(
        together < apart,
        "{:?}: {together} rows for the windows of one element, {apart} for three",
        F::ID
    );
}

#[test]
fn the_windows_of_one_element_share_a_decomposition_on_bn254() {
    the_windows_of_one_element_share_a_decomposition::<Bn254>();
}

#[test]
fn the_windows_of_one_element_share_a_decomposition_on_goldilocks() {
    the_windows_of_one_element_share_a_decomposition::<Goldilocks>();
}

#[test]
fn the_windows_of_one_element_share_a_decomposition_on_bls12_381() {
    the_windows_of_one_element_share_a_decomposition::<Bls12_381>();
}
