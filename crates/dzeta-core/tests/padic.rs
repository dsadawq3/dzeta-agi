//! Port of `tests/padic.cpp`: p-adic norm properties, the ultrametric
//! inequality, non-finite robustness, the adelic coupling matrix and the
//! adelic 9-wave accumulator.

use dzeta_core::field_state::{
    adelic_j, field_impulse_adelic_signature, field_token_wave, FieldWaveAdelicAccumulator,
    K_ADELIC_PRIMES,
};
use dzeta_core::padic_norm;

#[test]
fn padic() {
    // 1. Basic p-adic norm properties.
    assert!(padic_norm(0.0, 2) == 0.0);
    assert!(padic_norm(0.0, 3) == 0.0);
    assert!((padic_norm(1.0, 2) - 1.0).abs() < 1e-9);
    assert!((padic_norm(1.0, 5) - 1.0).abs() < 1e-9);

    // Powers of primes: |p^k|_p = p^{-k}.
    assert!((padic_norm(2.0, 2) - 0.5).abs() < 1e-9);
    assert!((padic_norm(4.0, 2) - 0.25).abs() < 1e-9);
    assert!((padic_norm(8.0, 2) - 0.125).abs() < 1e-9);
    assert!((padic_norm(3.0, 3) - (1.0 / 3.0)).abs() < 1e-9);
    assert!((padic_norm(9.0, 3) - (1.0 / 9.0)).abs() < 1e-9);
    assert!((padic_norm(5.0, 5) - 0.2).abs() < 1e-9);
    assert!((padic_norm(25.0, 5) - 0.04).abs() < 1e-9);

    // 2. Non-Archimedean ultrametric inequality: |x + y|_p <= max(|x|_p, |y|_p).
    const TEST_VALS: [f64; 11] = [
        0.125, 0.25, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0,
    ];
    for p in [2u32, 3u32, 5u32] {
        for &x in &TEST_VALS {
            for &y in &TEST_VALS {
                let nx = padic_norm(x, p);
                let ny = padic_norm(y, p);
                let nsum = padic_norm(x + y, p);
                let max_xy = nx.max(ny);
                assert!(
                    nsum <= max_xy * (1.0 + 1e-9),
                    "|x+y|_p = {nsum} > max({nx}, {ny}) for x = {x}, y = {y}, p = {p}"
                );
            }
        }
    }

    // 3. Robustness against NaN, Inf and subnormal inputs.
    assert!(padic_norm(f64::NAN, 2) == 0.0);
    assert!(padic_norm(f64::INFINITY, 2) == 0.0);
    assert!(padic_norm(f64::NEG_INFINITY, 2) == 0.0);
    assert!(padic_norm(1e-40, 2) == 0.0);

    // 4. Ultrametric coupling matrix J_pq = 1 / max(p, q).
    for &p in &K_ADELIC_PRIMES {
        for &q in &K_ADELIC_PRIMES {
            let jval = adelic_j(p, q);
            let expected = 1.0 / f64::from(p.max(q));
            assert!(
                (jval - expected).abs() < 1e-12,
                "J({p}, {q}) = {jval}, expected {expected}"
            );
        }
    }

    // 5. Adelic 9-wave accumulator.
    const WIDTH: usize = 64;
    let mut adelic_acc = FieldWaveAdelicAccumulator::new(WIDTH);
    let mut token_wave = vec![0.0f64; WIDTH];
    field_token_wave("quantum_logic", &mut token_wave);

    adelic_acc.push_adelic_wave(&token_wave, 1.2);
    let mut sig: Vec<f64> = Vec::new();
    adelic_acc.signature_into(&mut sig);
    assert_eq!(sig.len(), WIDTH, "signature width = {}", sig.len());

    let sig_norm: f64 = sig.iter().map(|v| v * v).sum::<f64>().sqrt();
    assert!(
        (sig_norm - 1.0).abs() < 1e-7,
        "adelic signature norm = {sig_norm}"
    );

    // 6. Signature consistency.
    let sig1 = field_impulse_adelic_signature("adelic wave field", WIDTH);
    let sig2 = field_impulse_adelic_signature("adelic wave field", WIDTH);
    assert!(sig1 == sig2, "adelic signature is not a pure function");
}
