//! `printf`-compatible number and token formatting.
//!
//! `std` has no `%g`, and the parity harness compares text, so the reference's
//! two formatters are reimplemented here:
//!
//! * [`g`] — C `printf("%.*g")` / `std::ostream::defaultfloat` semantics.
//! * [`escape_token`] — the dumper's token escaping (`\\`, `\p`, `\xNN`).

/// `printf("%.{precision}g", value)`.
///
/// Rules: `precision` significant digits, scientific notation when the decimal
/// exponent is below -4 or at least `precision`, trailing fractional zeros
/// removed, exponent printed with a sign and at least two digits.
pub fn g(value: f64, precision: usize) -> String {
    if value.is_nan() {
        return "nan".to_string();
    }
    if value.is_infinite() {
        return if value < 0.0 { "-inf" } else { "inf" }.to_string();
    }
    if value == 0.0 {
        // `printf` keeps the sign on negative zero.
        return if value.is_sign_negative() { "-0" } else { "0" }.to_string();
    }

    let precision = precision.max(1);
    let negative = value < 0.0;
    let magnitude = value.abs();

    // `{:.N e}` prints exactly N digits after the point, so `precision - 1`
    // yields the requested number of significant digits, already rounded and
    // normalized (a carry such as 9.99 -> 1.0e1 bumps the exponent).
    let scientific = format!("{:.*e}", precision - 1, magnitude);
    let (mantissa, exponent_text) = match scientific.split_once('e') {
        Some(parts) => parts,
        None => return scientific,
    };
    let exponent: i32 = exponent_text.parse().unwrap_or(0);
    let digits: String = mantissa.chars().filter(|character| *character != '.').collect();

    let mut text = String::with_capacity(precision + 8);
    if exponent < -4 || exponent >= precision as i32 {
        // Scientific: one digit, optional fraction, e±XX.
        text.push_str(&digits[..1]);
        let fraction = digits[1..].trim_end_matches('0');
        if !fraction.is_empty() {
            text.push('.');
            text.push_str(fraction);
        }
        text.push('e');
        text.push(if exponent < 0 { '-' } else { '+' });
        let absolute = exponent.unsigned_abs();
        if absolute < 10 {
            text.push('0');
        }
        text.push_str(&absolute.to_string());
    } else if exponent >= 0 {
        let split = exponent as usize + 1;
        text.push_str(&digits[..split]);
        let fraction = digits[split..].trim_end_matches('0');
        if !fraction.is_empty() {
            text.push('.');
            text.push_str(fraction);
        }
    } else {
        // 0.000ddd: leading zeros, then the significant digits.
        let mut fraction = String::with_capacity(digits.len() + 4);
        for _ in 0..(-exponent - 1) {
            fraction.push('0');
        }
        fraction.push_str(&digits);
        let fraction = fraction.trim_end_matches('0');
        text.push_str("0.");
        // Cannot be empty for a non-zero value, but keep the output valid.
        text.push_str(if fraction.is_empty() { "0" } else { fraction });
    }

    if negative {
        text.insert(0, '-');
    }
    text
}

/// `%g` with full double precision, as the parity dumper prints every float.
pub fn g17(value: f64) -> String {
    g(value, 17)
}

/// Escapes a token for the line-oriented dump: backslash, pipe and control
/// bytes only. Valid UTF-8 passes through untouched.
pub fn escape_token(token: &str) -> String {
    let mut out: Vec<u8> = Vec::with_capacity(token.len() + 4);
    for byte in token.bytes() {
        match byte {
            b'\\' => out.extend_from_slice(b"\\\\"),
            b'|' => out.extend_from_slice(b"\\p"),
            0x00..=0x1f | 0x7f => {
                const HEX: &[u8; 16] = b"0123456789abcdef";
                out.extend_from_slice(b"\\x");
                out.push(HEX[(byte >> 4) as usize]);
                out.push(HEX[(byte & 0x0f) as usize]);
            }
            _ => out.push(byte),
        }
    }
    match String::from_utf8(out) {
        Ok(text) => text,
        Err(error) => String::from_utf8_lossy(error.as_bytes()).into_owned(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_the_reference_parity_values() {
        // Both values come from dump.exe (tools/parity), captured text.
        assert_eq!(g17(0.005107576213566908), "0.005107576213566908");
        assert_eq!(g17(2481995.0), "2481995");
        assert_eq!(g17(0.0025196267875900774), "0.0025196267875900774");
        assert_eq!(g17(0.85982158297691236), "0.85982158297691236");
        assert_eq!(g17(2.289230384679164), "2.289230384679164");
        assert_eq!(g17(1.7302099258679), "1.7302099258679");
    }

    #[test]
    fn scientific_switch_follows_the_g_rules() {
        assert_eq!(g11(1.0e-4), "0.0001");
        assert_eq!(g11(1.0e-5), "1e-05");
        assert_eq!(g11(1.0e11), "1e+11");
        assert_eq!(g11(1.0e10), "10000000000");
        assert_eq!(g11(123456789012.0), "1.2345678901e+11");
        assert_eq!(g11(0.000123456789012345), "0.00012345678901");
    }

    fn g11(value: f64) -> String {
        g(value, 11)
    }

    #[test]
    fn precision_six_matches_cpp_default_stream_precision() {
        assert_eq!(g(2.289230384679164, 6), "2.28923");
        assert_eq!(g(0.0034445439948355746, 6), "0.00344454");
        assert_eq!(g(0.0012434575656328649, 6), "0.00124346");
        assert_eq!(g(1.0, 6), "1");
        assert_eq!(g(0.5, 6), "0.5");
        assert_eq!(g(100000.0, 6), "100000");
        assert_eq!(g(1000000.0, 6), "1e+06");
    }

    #[test]
    fn signed_zero_and_specials() {
        assert_eq!(g(-0.0, 6), "-0");
        assert_eq!(g(0.0, 17), "0");
        assert_eq!(g(f64::NAN, 6), "nan");
        assert_eq!(g(f64::INFINITY, 6), "inf");
        assert_eq!(g(f64::NEG_INFINITY, 6), "-inf");
    }

    #[test]
    fn escape_rules_match_the_dumper() {
        assert_eq!(escape_token("red"), "red");
        assert_eq!(escape_token("##the"), "##the");
        assert_eq!(escape_token("a|b"), "a\\pb");
        assert_eq!(escape_token("a\\b"), "a\\\\b");
        assert_eq!(escape_token("a\nb"), "a\\x0ab");
        assert_eq!(escape_token("\u{7f}"), "\\x7f");
        // UTF-8 passes through byte for byte.
        assert_eq!(escape_token("привет"), "привет");
    }
}
