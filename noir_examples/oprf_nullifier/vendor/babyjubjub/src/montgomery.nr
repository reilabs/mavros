use super::BabyJubJubPoint;
use fr::{check_mul_eq, Fr, fr};

// Reference: https://github.com/iden3/circomlib/blob/master/circuits/montgomery.circom

pub struct MontgomeryPoint {
    pub u: Fr,
    pub v: Fr,
}
global MONT_A: Fr = fr(168698);
global MONT_B: Fr = fr(1);

impl BabyJubJubPoint {
    /*
               1 + y       1 + y
    [u, v] = [ -------  , ---------- ]
                1 - y      (1 - y)x
    */
    unconstrained fn to_montgomery_unconstrained(self) -> (Fr, Fr) {
        let u = (fr(1) + self.y) / (fr(1) - self.y);
        let v = u / self.x;
        (u, v)
    }
    pub fn to_montgomery(self) -> MontgomeryPoint {
        // Safety: cast to unconstrained field
        let (u, v) = unsafe { self.to_montgomery_unconstrained() };

        check_mul_eq(
            u,
            fr(1) - self.y,
            fr(1) + self.y,
            "Montgomery u mapping constraint failed: u*(1-y) != 1+y",
        );
        check_mul_eq(v, self.x, u, "Montgomery v mapping constraint failed: v*x != u");

        MontgomeryPoint { u, v }
    }
    /*
                u    u - 1
    [x, y] = [ ---, ------- ]
                v    u + 1
    */
    pub unconstrained fn from_montgomery_unconstrained(p: MontgomeryPoint) -> (Fr, Fr) {
        let x = p.u / p.v;
        let y = (p.u - fr(1)) / (p.u + fr(1));
        (x, y)
    }

    pub fn from_montgomery(p: MontgomeryPoint) -> Self {
        // Safety: cast to unconstrained field
        let (x, y) = unsafe { Self::from_montgomery_unconstrained(p) };

        check_mul_eq(x, p.v, p.u, "From Montgomery x constraint failed: x*v != u");
        check_mul_eq(
            y,
            p.u + fr(1),
            p.u - fr(1),
            "From Montgomery y constraint failed: y*(u+1) != (u-1)",
        );

        BabyJubJubPoint { x, y }
    }
}

impl MontgomeryPoint {
    unconstrained fn add_lambda_unconstrained(self, q: MontgomeryPoint) -> Fr {
        (q.v - self.v) / (q.u - self.u)
    }

    // precondition: if the points are the same, use double() because it throws divide by zero error with add
    pub fn add(self, q: MontgomeryPoint) -> MontgomeryPoint {
        // Safety: cast to unconstrained field
        let lambda = unsafe { Self::add_lambda_unconstrained(self, q) };
        check_mul_eq(
            lambda,
            q.u - self.u,
            q.v - self.v,
            "Montgomery add slope constraint failed",
        );
        let u3 = MONT_B * lambda * lambda - MONT_A - self.u - q.u;
        let v3 = lambda * (self.u - u3) - self.v;
        MontgomeryPoint { u: u3, v: v3 }
    }
    unconstrained fn double_lambda_unconstrained(self) -> Fr {
        let u = self.u;
        let v = self.v;
        let num = fr(3) * u * u + fr(2) * MONT_A * u + fr(1);
        let den = fr(2) * v;
        num / den
    }

    pub fn double(self) -> MontgomeryPoint {
        // Safety: cast to unconstrained field
        // lambda = (3*u^2 + 2*A*u + 1) / (2*v)
        let lambda = unsafe { Self::double_lambda_unconstrained(self) };
        let num = fr(3) * self.u * self.u + fr(2) * MONT_A * self.u + fr(1);
        let den = fr(2) * self.v;
        check_mul_eq(lambda, den, num, "Montgomery double slope constraint failed");

        let u3 = MONT_B * lambda * lambda - MONT_A - fr(2) * self.u;
        let v3 = lambda * (self.u - u3) - self.v;

        MontgomeryPoint { u: u3, v: v3 }
    }
}

#[field(bn254)]
#[test]
fn test_edwards_to_montgomery_and_back() {
    let g = BabyJubJubPoint::generator();
    let mg = g.to_montgomery();
    let result = BabyJubJubPoint::from_montgomery(mg);

    assert_eq(result.x, g.x, "x is not equal");
    assert_eq(result.y, g.y, "y is not equal");
}

#[field(bn254)]
#[test]
fn test_montgomery_double() {
    let g = BabyJubJubPoint::generator();
    let g2_edwards = g.add(g);
    let mg = g.to_montgomery();
    let mg2 = mg.double();
    let g2_from_montgomery = BabyJubJubPoint::from_montgomery(mg2);

    assert_eq(g2_from_montgomery.x, g2_edwards.x, "x is not equal");
    assert_eq(g2_from_montgomery.y, g2_edwards.y, "y is not equal");
}

#[field(bn254)]
#[test]
fn test_montgomery_add() {
    // Generator point
    let g = BabyJubJubPoint::generator();
    // g2 = g + g
    let g2_edwards = g.add(g);

    // g3 = g + g2
    let g3_edwards = g.add(g2_edwards);

    let mg = g.to_montgomery();
    let mg2 = g2_edwards.to_montgomery();
    let mg3 = mg.add(mg2);
    let g3_from_montgomery = BabyJubJubPoint::from_montgomery(mg3);

    assert_eq(g3_from_montgomery.x, g3_edwards.x, "x is not equal");
    assert_eq(g3_from_montgomery.y, g3_edwards.y, "y is not equal");
}
