// `RuntimeBigNum` and `BigNumParams` on the limbs and the product check of the Mavros standard
// library, on every field. Only what the RSA signature check needs is provided.
mod small_limbs;

pub mod params {
    pub use crate::small_limbs::BigNumParams;
}

pub use small_limbs::RuntimeBigNum;
