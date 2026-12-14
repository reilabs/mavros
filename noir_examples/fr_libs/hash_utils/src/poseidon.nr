use crate::double;
use fr::{Fr, fr};

pub fn sbox<let T: u32>(mut state: [Fr; T]) -> [Fr; T] {
    state.map(|x| sbox_e(x))
}

pub fn sbox_e(mut x: Fr) -> Fr {
    let mut result = x * x;
    result *= result;
    result * x
}

pub fn mds_2(state: [Fr; 2]) -> [Fr; 2] {
    let sum = state[0] + state[1];
    [sum + state[0], sum + state[1]]
}

pub fn mds_3(state: [Fr; 3]) -> [Fr; 3] {
    let sum = state.reduce(|a, b| a + b);
    let mut ret_val = [fr(0); 3];
    ret_val[0] = state[0] + sum;
    ret_val[1] = fr(2) * state[1] + sum;
    ret_val[2] = state[2] + sum;
    ret_val
}

pub fn mds_4(mut state: [Fr; 4]) -> [Fr; 4] {
    let t_0 = state[0] + state[1];
    let t_1 = state[2] + state[3];
    let t_2 = double(state[1]) + t_1;
    let t_3 = double(state[3]) + t_0;
    let t_4 = double(double(t_1)) + t_3;
    let t_5 = double(double(t_0)) + t_2;
    state[0] = t_3 + t_5;
    state[1] = t_5;
    state[2] = t_2 + t_4;
    state[3] = t_4;
    state
}
