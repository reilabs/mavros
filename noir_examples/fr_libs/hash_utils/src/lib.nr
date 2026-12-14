pub mod poseidon;
use fr::{Fr, fr};

pub fn mat_mul<let T: u32>(mut state: [Fr; T], mat: [[Fr; T]; T]) -> [Fr; T] {
    let mut result = [fr(0); T];
    for i in 0..T {
        for j in 0..T {
            result[i] += state[j] * mat[i][j];
        }
    }
    result
}

pub fn vec_add<let T: u32>(lhs: [Fr; T], rhs: [Fr; T]) -> [Fr; T] {
    let mut result = [fr(0); T];
    for i in 0..T {
        result[i] = lhs[i] + rhs[i];
    }
    result
}
fn double(x: Fr) -> Fr {
    fr(2) * x
}

pub fn square(x: Fr) -> Fr {
    x * x
}
