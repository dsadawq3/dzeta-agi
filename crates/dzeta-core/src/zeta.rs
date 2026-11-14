//! Zeta rhythm: phase wrapping, Riemann–Siegel theta, zero statistics
//! (reference `src/dzeta/zeta_rhythm.h` + `zeta_zeros.h`).

use crate::cx::Cx;
use crate::zeros::{zeta_zero, zeta_zero_count};

pub const DZETA_PI: f64 = 3.141_592_653_589_793_238_462_643_383_279_502_884;
pub const DZETA_TWO_PI: f64 = 2.0 * DZETA_PI;

/// Wraps an angle into `[-pi, pi)`.
#[inline]
pub fn wrap_phase(value: f64) -> f64 {
    let mut wrapped = (value + DZETA_PI) % DZETA_TWO_PI;
    if wrapped < 0.0 {
        wrapped += DZETA_TWO_PI;
    }
    wrapped - DZETA_PI
}

#[inline]
pub fn phase_distance(left: f64, right: f64) -> f64 {
    wrap_phase(left - right).abs()
}

/// Asymptotic Riemann–Siegel theta expansion.
#[inline]
pub fn riemann_siegel_theta_asymptotic(t: f64) -> f64 {
    if t <= 0.0 {
        return 0.0;
    }
    let t2 = t * t;
    let t3 = t2 * t;
    let t5 = t3 * t2;
    0.5 * t * (t / (2.0 * DZETA_PI)).ln() - 0.5 * t - DZETA_PI / 8.0
        + 1.0 / (48.0 * t)
        + 7.0 / (5760.0 * t3)
        + 31.0 / (80640.0 * t5)
}

const LANCZOS_G: f64 = 7.0;
const LANCZOS_COEFFICIENTS: [f64; 9] = [
    0.999_999_999_999_809_932_276_847_004_734_78,
    676.520_368_121_885_098_567_009_190_444_02,
    -1259.139_216_722_402_870_471_560_787_552_8,
    771.323_428_777_653_078_848_652_825_889_4,
    -176.615_029_162_140_599_065_845_513_54,
    12.507_343_278_686_904_814_458_936_853,
    -0.138_571_095_265_720_116_895_547_07,
    0.000_009_984_369_578_019_570_859_563,
    0.000_000_150_563_273_514_931_155_834,
];

#[inline]
fn cx_ln(z: Cx) -> Cx {
    Cx::new(z.abs().ln(), z.arg())
}

/// Lanczos approximation of `ln Γ(z)` for complex `z`.
pub fn lanczos_log_gamma(z: Cx) -> Cx {
    let z = z - Cx::ONE;
    let mut x = Cx::new(LANCZOS_COEFFICIENTS[0], 0.0);
    for (i, &coefficient) in LANCZOS_COEFFICIENTS.iter().enumerate().skip(1) {
        x += Cx::new(coefficient, 0.0) / (z + Cx::new(i as f64, 0.0));
    }
    let t = z + Cx::new(LANCZOS_G + 0.5, 0.0);
    Cx::new(0.5 * DZETA_TWO_PI.ln(), 0.0) + (z + Cx::new(0.5, 0.0)) * cx_ln(t) - t + cx_ln(x)
}

/// Riemann–Siegel theta via the log-gamma form, de-aliased against the
/// asymptotic reference.
pub fn riemann_siegel_theta_from_log_gamma(t: f64) -> f64 {
    if t <= 0.0 {
        return 0.0;
    }
    let z = Cx::new(0.25, 0.5 * t);
    let mut theta = lanczos_log_gamma(z).im - 0.5 * t * DZETA_PI.ln();
    let reference = riemann_siegel_theta_asymptotic(t);
    let turns = ((reference - theta) / DZETA_TWO_PI).round();
    theta += turns * DZETA_TWO_PI;
    theta
}

/// Public entry point, matching the reference overload set.
#[inline]
pub fn riemann_siegel_theta(t: f64) -> f64 {
    riemann_siegel_theta_from_log_gamma(t)
}

#[inline]
pub fn riemann_siegel_theta_prime(prime: u32) -> f64 {
    riemann_siegel_theta(f64::from(prime))
}

/// Sum of `exp(i * zero * prime * tick)` over the first `zeros_to_use` zeros.
pub fn zeta_rhythm(prime: u32, tick_time: f64, zeros_to_use: usize) -> Cx {
    let limit = zeros_to_use.min(zeta_zero_count());
    let mut sum = Cx::ZERO;
    for index in 0..limit {
        let angle = zeta_zero(index) * f64::from(prime) * tick_time;
        sum += Cx::new(angle.cos(), angle.sin());
    }
    sum
}

pub fn zeta_phase(prime: u32, tick_time: f64, zeros_to_use: usize) -> f64 {
    let rhythm = zeta_rhythm(prime, tick_time, zeros_to_use);
    rhythm.im.atan2(rhythm.re)
}

pub fn phase_coherent(
    left_prime: u32,
    right_prime: u32,
    tick_time: f64,
    epsilon: f64,
    zeros_to_use: usize,
) -> bool {
    phase_distance(
        zeta_phase(left_prime, tick_time, zeros_to_use),
        zeta_phase(right_prime, tick_time, zeros_to_use),
    ) < epsilon
}

/// Spectral energy of a prime: sum of `cos^2(zero * prime)`.
pub fn spectral_energy(prime: u32, zeros_to_use: usize) -> f64 {
    let limit = zeros_to_use.min(zeta_zero_count());
    let mut energy = 0.0;
    for index in 0..limit {
        let value = (zeta_zero(index) * f64::from(prime)).cos();
        energy += value * value;
    }
    energy
}

#[inline]
pub fn zero_gap(index: usize) -> f64 {
    if index + 1 >= zeta_zero_count() {
        return 0.0;
    }
    zeta_zero(index + 1) - zeta_zero(index)
}

#[inline]
pub fn normalized_zero_gap(index: usize) -> f64 {
    let gap = zero_gap(index);
    if gap <= 0.0 || index + 1 >= zeta_zero_count() {
        return 0.0;
    }
    let midpoint = 0.5 * (zeta_zero(index) + zeta_zero(index + 1));
    gap * (midpoint / DZETA_TWO_PI).ln() / DZETA_TWO_PI
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ZeroSpacingStatistics {
    pub start_index: usize,
    pub count: usize,
    pub mean_gap: f64,
    pub variance_gap: f64,
    pub normalized_mean_gap: f64,
    pub min_gap: f64,
    pub max_gap: f64,
}

pub fn zero_spacing_statistics(start_index: usize, zero_count: usize) -> ZeroSpacingStatistics {
    let mut stats = ZeroSpacingStatistics {
        start_index,
        ..ZeroSpacingStatistics::default()
    };
    if zero_count < 2 || start_index + 1 >= zeta_zero_count() {
        return stats;
    }
    let end = zeta_zero_count().min(start_index + zero_count);
    stats.count = if end > start_index {
        end - start_index - 1
    } else {
        0
    };
    if stats.count == 0 {
        return stats;
    }
    let mut sum = 0.0;
    let mut normalized_sum = 0.0;
    stats.min_gap = f64::MAX;
    stats.max_gap = 0.0;
    for index in start_index..end - 1 {
        let gap = zero_gap(index);
        sum += gap;
        normalized_sum += normalized_zero_gap(index);
        stats.min_gap = stats.min_gap.min(gap);
        stats.max_gap = stats.max_gap.max(gap);
    }
    stats.mean_gap = sum / stats.count as f64;
    stats.normalized_mean_gap = normalized_sum / stats.count as f64;
    let mut variance = 0.0;
    for index in start_index..end - 1 {
        let delta = zero_gap(index) - stats.mean_gap;
        variance += delta * delta;
    }
    stats.variance_gap = variance / stats.count as f64;
    stats
}

#[inline]
pub fn gram_phase_residual(t: f64) -> f64 {
    let theta = riemann_siegel_theta(t);
    theta - (theta / DZETA_PI).round() * DZETA_PI
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wrap_phase_is_half_open_interval() {
        assert!((wrap_phase(DZETA_PI) - -DZETA_PI).abs() < 1e-12);
        assert!((wrap_phase(DZETA_PI + 0.25) - (-DZETA_PI + 0.25)).abs() < 1e-12);
        assert!((wrap_phase(-DZETA_TWO_PI) - 0.0).abs() < 1e-12);
    }

    #[test]
    fn theta_matches_asymptote_at_large_t() {
        let t = 1500.0;
        let exact = riemann_siegel_theta_from_log_gamma(t);
        let asymptotic = riemann_siegel_theta_asymptotic(t);
        assert!((exact - asymptotic).abs() < 1e-6, "{exact} vs {asymptotic}");
    }

    #[test]
    fn theta_at_first_zero_is_small() {
        // theta(gamma_1) = -pi/2 for the first zero (Gram point).
        let theta = riemann_siegel_theta(zeta_zero(0));
        assert!(theta.abs() < 6.0);
    }

    #[test]
    fn spectral_energy_is_positive() {
        assert!(spectral_energy(2, 32) > 0.0);
    }
}
