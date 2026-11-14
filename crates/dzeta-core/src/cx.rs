//! Minimal `std::complex<double>`-compatible type.
//!
//! The reference mixes `std::complex<dz_real>` everywhere and relies on exact
//! IEEE operation order, so this type spells the arithmetic out instead of
//! going through a generic complex crate.

use std::fmt;
use std::ops::{
    Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign,
};

/// Complex number with `f64` parts, layout-compatible with `[f64; 2]`.
#[derive(Clone, Copy, Default, PartialEq)]
#[repr(C)]
pub struct Cx {
    pub re: f64,
    pub im: f64,
}

impl Cx {
    pub const ZERO: Cx = Cx { re: 0.0, im: 0.0 };
    pub const ONE: Cx = Cx { re: 1.0, im: 0.0 };
    pub const I: Cx = Cx { re: 0.0, im: 1.0 };

    #[inline(always)]
    pub const fn new(re: f64, im: f64) -> Self {
        Cx { re, im }
    }

    #[inline(always)]
    pub fn from_polar(r: f64, theta: f64) -> Self {
        Cx {
            re: r * theta.cos(),
            im: r * theta.sin(),
        }
    }

    /// Squared magnitude, `re^2 + im^2` (the reference `complex_norm`).
    #[inline(always)]
    pub fn norm(self) -> f64 {
        self.re * self.re + self.im * self.im
    }

    #[inline(always)]
    pub fn abs(self) -> f64 {
        self.norm().sqrt()
    }

    /// Phase angle, matching `std::arg` (atan2).
    #[inline(always)]
    pub fn arg(self) -> f64 {
        self.im.atan2(self.re)
    }

    #[inline(always)]
    pub fn conj(self) -> Self {
        Cx {
            re: self.re,
            im: -self.im,
        }
    }

    #[inline(always)]
    pub fn scale(self, factor: f64) -> Self {
        Cx {
            re: self.re * factor,
            im: self.im * factor,
        }
    }

    #[inline(always)]
    pub fn is_finite(self) -> bool {
        self.re.is_finite() && self.im.is_finite()
    }
}

/// `conj(left) * right`, exactly as the reference `conjugate_multiply`.
#[inline(always)]
pub fn conjugate_multiply(left: Cx, right: Cx) -> Cx {
    Cx {
        re: left.re * right.re + left.im * right.im,
        im: left.re * right.im - left.im * right.re,
    }
}

impl fmt::Debug for Cx {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "({}, {})", self.re, self.im)
    }
}

impl Add for Cx {
    type Output = Cx;
    #[inline(always)]
    fn add(self, rhs: Cx) -> Cx {
        Cx {
            re: self.re + rhs.re,
            im: self.im + rhs.im,
        }
    }
}

impl Sub for Cx {
    type Output = Cx;
    #[inline(always)]
    fn sub(self, rhs: Cx) -> Cx {
        Cx {
            re: self.re - rhs.re,
            im: self.im - rhs.im,
        }
    }
}

impl Mul for Cx {
    type Output = Cx;
    #[inline(always)]
    fn mul(self, rhs: Cx) -> Cx {
        Cx {
            re: self.re * rhs.re - self.im * rhs.im,
            im: self.re * rhs.im + self.im * rhs.re,
        }
    }
}

impl Div for Cx {
    type Output = Cx;
    #[inline(always)]
    fn div(self, rhs: Cx) -> Cx {
        let denom = rhs.re * rhs.re + rhs.im * rhs.im;
        Cx {
            re: (self.re * rhs.re + self.im * rhs.im) / denom,
            im: (self.im * rhs.re - self.re * rhs.im) / denom,
        }
    }
}

impl Neg for Cx {
    type Output = Cx;
    #[inline(always)]
    fn neg(self) -> Cx {
        Cx {
            re: -self.re,
            im: -self.im,
        }
    }
}

impl Mul<f64> for Cx {
    type Output = Cx;
    #[inline(always)]
    fn mul(self, rhs: f64) -> Cx {
        Cx {
            re: self.re * rhs,
            im: self.im * rhs,
        }
    }
}

impl Mul<Cx> for f64 {
    type Output = Cx;
    #[inline(always)]
    fn mul(self, rhs: Cx) -> Cx {
        Cx {
            re: self * rhs.re,
            im: self * rhs.im,
        }
    }
}

impl Div<f64> for Cx {
    type Output = Cx;
    #[inline(always)]
    fn div(self, rhs: f64) -> Cx {
        Cx {
            re: self.re / rhs,
            im: self.im / rhs,
        }
    }
}

impl AddAssign for Cx {
    #[inline(always)]
    fn add_assign(&mut self, rhs: Cx) {
        self.re += rhs.re;
        self.im += rhs.im;
    }
}

impl SubAssign for Cx {
    #[inline(always)]
    fn sub_assign(&mut self, rhs: Cx) {
        self.re -= rhs.re;
        self.im -= rhs.im;
    }
}

impl MulAssign for Cx {
    #[inline(always)]
    fn mul_assign(&mut self, rhs: Cx) {
        *self = *self * rhs;
    }
}

impl MulAssign<f64> for Cx {
    #[inline(always)]
    fn mul_assign(&mut self, rhs: f64) {
        self.re *= rhs;
        self.im *= rhs;
    }
}

impl DivAssign<f64> for Cx {
    #[inline(always)]
    fn div_assign(&mut self, rhs: f64) {
        self.re /= rhs;
        self.im /= rhs;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multiply_matches_complex_algebra() {
        let a = Cx::new(1.0, 2.0);
        let b = Cx::new(-3.0, 0.5);
        let p = a * b;
        assert_eq!(p.re, 1.0 * -3.0 - 2.0 * 0.5);
        assert_eq!(p.im, 1.0 * 0.5 + 2.0 * -3.0);
    }

    #[test]
    fn conjugate_multiply_is_conj_times() {
        let a = Cx::new(0.3, -1.2);
        let b = Cx::new(2.0, 0.7);
        let direct = conjugate_multiply(a, b);
        let via = a.conj() * b;
        assert!((direct.re - via.re).abs() < 1e-15);
        assert!((direct.im - via.im).abs() < 1e-15);
    }

    #[test]
    fn norm_is_squared_magnitude() {
        assert_eq!(Cx::new(3.0, 4.0).abs(), 5.0);
    }
}
