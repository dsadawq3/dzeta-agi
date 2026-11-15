//! `persist` slice of `impl Field` — model v2/v3 read/write
//! (`token_field.h:1623-2236`).
//!
//! v2 is the byte layout of the C++ build. Every `dz_real` crosses the
//! boundary as `long double`, whose width is a property of the *build*:
//!
//! * MSVC: `long double` is 8 bytes, i.e. a plain little-endian `f64`.
//! * GCC/MinGW: 16 bytes — an x87 80-bit extended value (8-byte mantissa,
//!   2-byte sign|exponent, 6 zero padding bytes).
//!
//! The reference models on this machine were written by a MinGW build
//! (verified against `benchmarks/models/dzeta_tinystories_v3.dzeta.bin`:
//! `learning_rate = 0.32` only decodes at a 16-byte stride), so the reader
//! autodetects the width from the header knobs and the writer uses
//! `Field::model_real_width` (default 16).
//!
//! v3 keeps the record order and the `f32` quantization scale, but vector
//! components are `i16` (max-abs grid) instead of reals, so the real width
//! only affects scalars there.
//!
//! The reader emulates `std::istream` semantics: a short `read_pod` poisons a
//! sticky flag, and the reference only surfaces it at counted boundaries
//! (`read_count`, vectors, strings, trailer), so the diagnostics match.

use std::fs::File;
use std::io::{Read, Write};

use crate::cx::Cx;
use crate::error::DzetaError;
use crate::rng::{entropy_seed, Mt19937_64};

use super::{ContextPrototype, TokenOscillator};

const MODEL_MAGIC: &str = "DZETA_OSC_FIELD";
const MODEL_VERSION: u32 = 2;
const MODEL_VERSION_COMPACT: u32 = 3;
/// Optional trailer carrying the scoring knobs. Files without it load with
/// defaults; older builds stop reading before it.
const SCORING_TRAILER_MAGIC: &str = "DZETA_SCORING";
/// Tagged inside v3 so a future codec does not need another version bump;
/// 0 is reserved as invalid to catch zero-filled corruption.
const QUANT_SCHEME_INT16_MAXABS: u8 = 1;
const MAX_SERIALIZED_STRING_BYTES: usize = 64 * 1024 * 1024;
const MAX_SERIALIZED_VECTOR_ITEMS: usize = 16 * 1024 * 1024;
const MAX_PROTOTYPES_PER_TOKEN: usize = 1024;
/// Upper bound handed to `Vec::reserve` for a corrupt oscillator count.
const OSCILLATOR_RESERVE_CAP: usize = 4096;

/// `long double` widths the format can carry.
pub(crate) const REAL_WIDTH_F64: usize = 8;
pub(crate) const REAL_WIDTH_X87: usize = 16;

// ---- x87 80-bit extended reals -----------------------------------------

/// `m * 2^exponent` without intermediate overflow/underflow for the
/// exponent range an f80 can produce.
fn scale_pow2(value: f64, exponent: i32) -> f64 {
    let mut value = value;
    let mut exponent = exponent;
    while exponent > 1000 {
        value *= 2f64.powi(1000);
        exponent -= 1000;
    }
    while exponent < -1000 {
        value *= 2f64.powi(-1000);
        exponent += 1000;
    }
    value * 2f64.powi(exponent)
}

/// Decodes the 10 meaningful bytes of an x87 extended value.
fn f80_to_f64(raw: &[u8; 16]) -> f64 {
    let mantissa = u64::from_le_bytes(raw[0..8].try_into().expect("8 bytes"));
    let sign_exponent = u16::from_le_bytes([raw[8], raw[9]]);
    let sign = if sign_exponent & 0x8000 != 0 {
        -1.0
    } else {
        1.0
    };
    let exponent = i32::from(sign_exponent & 0x7FFF);
    if exponent == 0x7FFF {
        let fraction = mantissa & 0x7FFF_FFFF_FFFF_FFFF;
        return if fraction == 0 {
            sign * f64::INFINITY
        } else {
            f64::NAN
        };
    }
    // exp == 0 is the subnormal (pseudo-denormal) case: bias is 16382.
    let binary_exponent = if exponent == 0 {
        -16382 - 63
    } else {
        exponent - 16383 - 63
    };
    sign * scale_pow2(mantissa as f64, binary_exponent)
}

/// Encodes an `f64` as a 16-byte x87 extended value (10 meaningful bytes,
/// 6 zero padding bytes, matching the reference's zeroed buffer).
fn f64_to_f80(value: f64) -> [u8; 16] {
    let mut out = [0u8; 16];
    let bits = value.to_bits();
    let sign = ((bits >> 63) as u16) << 15;
    let exponent_bits = ((bits >> 52) & 0x7FF) as i32;
    let fraction = bits & 0x000F_FFFF_FFFF_FFFF;

    let (mantissa, stored_exponent) = if exponent_bits == 0x7FF {
        let mut mantissa = 1u64 << 63;
        if fraction != 0 {
            // Quiet NaN keeps its payload significance in bit 62.
            mantissa |= 1 << 62;
        }
        (mantissa, 0x7FFFu16)
    } else if exponent_bits == 0 && fraction == 0 {
        // +/-0 is stored as all zeros, like an initialised FPU register.
        (0u64, 0u16)
    } else if exponent_bits == 0 {
        // f64 subnormal: value = fraction * 2^-1074, normalise the mantissa.
        let shift = fraction.leading_zeros() as i32;
        let mantissa = fraction << shift;
        (mantissa, (15372 - shift) as u16)
    } else {
        (
            (1u64 << 63) | (fraction << 11),
            (exponent_bits - 1023 + 16383) as u16,
        )
    };

    out[0..8].copy_from_slice(&mantissa.to_le_bytes());
    out[8..10].copy_from_slice(&(sign | stored_exponent).to_le_bytes());
    out
}

/// Header probe: does the payload look like 8-byte reals? The reference
/// clamps these knobs, so an 8-byte decode of a 16-byte file lands far
/// outside every range; the trailing counts must also be sane.
fn detect_real_width(bytes: &[u8], offset: usize) -> usize {
    const KNOBS: usize = 9;
    const COUNTS: usize = 7;
    if offset + (KNOBS + 4) * 8 > bytes.len() {
        return REAL_WIDTH_X87;
    }
    let mut knobs = [0.0f64; KNOBS];
    for (index, slot) in knobs.iter_mut().enumerate() {
        let start = offset + index * 8;
        *slot = f64::from_le_bytes(bytes[start..start + 8].try_into().expect("8 bytes"));
    }
    let counts_start = offset + KNOBS * 8;
    let mut counts_sane = true;
    for index in 0..COUNTS.min(4) {
        let start = counts_start + index * 8;
        let value = u64::from_le_bytes(bytes[start..start + 8].try_into().expect("8 bytes"));
        counts_sane &= (1..=10_000_000).contains(&value);
    }
    let knobs_sane = knobs.iter().all(|value| value.is_finite())
        && (1.0e-4..=1.0).contains(&knobs[0])
        && (0.0..=2.0).contains(&knobs[1])
        && (0.0..=1.0).contains(&knobs[5]);
    if counts_sane && knobs_sane {
        REAL_WIDTH_F64
    } else {
        REAL_WIDTH_X87
    }
}

// ---- writer ------------------------------------------------------------

fn write_u32(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn write_u64(out: &mut Vec<u8>, value: u64) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn write_count(out: &mut Vec<u8>, value: usize) {
    write_u64(out, value as u64);
}

fn write_f32(out: &mut Vec<u8>, value: f32) {
    out.extend_from_slice(&value.to_le_bytes());
}

/// `write_real` — the `long double` payload, 8 or 16 bytes on disk.
fn write_real(out: &mut Vec<u8>, value: f64, real_width: usize) {
    if real_width == REAL_WIDTH_X87 {
        out.extend_from_slice(&f64_to_f80(value));
    } else {
        out.extend_from_slice(&value.to_le_bytes());
    }
}

fn write_string(out: &mut Vec<u8>, value: &str) {
    write_count(out, value.len());
    out.extend_from_slice(value.as_bytes());
}

fn write_real_vector(out: &mut Vec<u8>, values: &[f64], real_width: usize) {
    write_count(out, values.len());
    for value in values {
        write_real(out, *value, real_width);
    }
}

fn write_complex_vector(out: &mut Vec<u8>, values: &[Cx], real_width: usize) {
    write_count(out, values.len());
    for value in values {
        write_real(out, value.re, real_width);
        write_real(out, value.im, real_width);
    }
}

fn write_scalar_u64_vector(out: &mut Vec<u8>, values: &[u64]) {
    write_count(out, values.len());
    for value in values {
        write_u64(out, *value);
    }
}

// ---- v3 quantization ---------------------------------------------------

/// `max_abs / 32767` over the finite components; 0 when the vector is all
/// zeros or the `f32` cast overflows (an infinite scale would make the file
/// permanently unloadable, so the vector is stored as zeros instead).
fn complex_scale(values: &[Cx]) -> f32 {
    let mut max_abs = 0.0f64;
    for value in values {
        let re = value.re.abs();
        let im = value.im.abs();
        if re.is_finite() {
            max_abs = max_abs.max(re);
        }
        if im.is_finite() {
            max_abs = max_abs.max(im);
        }
    }
    let scale = if max_abs > 0.0 {
        (max_abs / 32767.0) as f32
    } else {
        0.0f32
    };
    if scale.is_finite() { scale } else { 0.0f32 }
}

fn real_scale(values: &[f64]) -> f32 {
    let mut max_abs = 0.0f64;
    for value in values {
        let magnitude = value.abs();
        if magnitude.is_finite() {
            max_abs = max_abs.max(magnitude);
        }
    }
    let scale = if max_abs > 0.0 {
        (max_abs / 32767.0) as f32
    } else {
        0.0f32
    };
    if scale.is_finite() { scale } else { 0.0f32 }
}

/// Round half away from zero (`std::llround`), then clamp to the 15-bit grid.
fn quantize(raw: f64, scale: f32) -> i16 {
    if scale <= 0.0 || !raw.is_finite() {
        return 0;
    }
    let rounded = (raw / f64::from(scale)).round();
    let clamped = rounded.clamp(-32767.0, 32767.0);
    clamped as i16
}

fn dequantize(stored: i16, scale: f32) -> f64 {
    f64::from(stored) * f64::from(scale)
}

fn write_quantized_complex_vector(out: &mut Vec<u8>, values: &[Cx]) {
    write_count(out, values.len());
    let scale = complex_scale(values);
    write_f32(out, scale);
    for value in values {
        out.extend_from_slice(&quantize(value.re, scale).to_le_bytes());
        out.extend_from_slice(&quantize(value.im, scale).to_le_bytes());
    }
}

fn write_quantized_real_vector(out: &mut Vec<u8>, values: &[f64]) {
    write_count(out, values.len());
    let scale = real_scale(values);
    write_f32(out, scale);
    for value in values {
        out.extend_from_slice(&quantize(*value, scale).to_le_bytes());
    }
}

// ---- reader ------------------------------------------------------------

struct ModelReader<'a> {
    bytes: &'a [u8],
    pos: usize,
    /// Sticky `failbit` counterpart.
    failed: bool,
    /// `long double` payload width, fixed by the header probe.
    real_width: usize,
}

impl<'a> ModelReader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        ModelReader {
            bytes,
            pos: 0,
            failed: false,
            real_width: REAL_WIDTH_F64,
        }
    }

    fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.pos)
    }

    /// `istream::read` equivalent: a short read poisons the reader instead of
    /// erroring on the spot, because the reference only checks the stream at
    /// counted boundaries.
    fn take(&mut self, count: usize) -> Option<&'a [u8]> {
        if self.failed || self.remaining() < count {
            self.failed = true;
            return None;
        }
        let start = self.pos;
        self.pos += count;
        Some(&self.bytes[start..start + count])
    }

    fn read_u8_pod(&mut self) -> u8 {
        self.take(1).map_or(0, |raw| raw[0])
    }

    fn read_u32_pod(&mut self) -> u32 {
        self.take(4)
            .map_or(0, |raw| u32::from_le_bytes(raw.try_into().expect("4 bytes")))
    }

    fn read_f32_pod(&mut self) -> f32 {
        self.take(4)
            .map_or(0.0, |raw| f32::from_le_bytes(raw.try_into().expect("4 bytes")))
    }

    fn read_i16_pod(&mut self) -> i16 {
        self.take(2)
            .map_or(0, |raw| i16::from_le_bytes(raw.try_into().expect("2 bytes")))
    }

    fn read_real(&mut self) -> f64 {
        if self.real_width == REAL_WIDTH_X87 {
            self.take(16)
                .map_or(0.0, |raw| f80_to_f64(raw.try_into().expect("16 bytes")))
        } else {
            self.take(8)
                .map_or(0.0, |raw| f64::from_le_bytes(raw.try_into().expect("8 bytes")))
        }
    }

    fn read_count(&mut self, label: &str) -> crate::Result<usize> {
        let Some(raw) = self.take(8) else {
            return Err(DzetaError::format(format!("truncated model count: {label}")));
        };
        let stored = u64::from_le_bytes(raw.try_into().expect("8 bytes"));
        usize::try_from(stored)
            .map_err(|_| DzetaError::format(format!("model count is too large: {label}")))
    }

    fn read_string(&mut self, label: &str) -> crate::Result<String> {
        let size = self.read_count(label)?;
        if size > MAX_SERIALIZED_STRING_BYTES {
            return Err(DzetaError::format(format!(
                "model string is too large: {label}"
            )));
        }
        let Some(raw) = self.take(size) else {
            return Err(DzetaError::format(format!(
                "truncated model string: {label}"
            )));
        };
        String::from_utf8(raw.to_vec())
            .map_err(|_| DzetaError::format(format!("model string is not utf-8: {label}")))
    }

    fn read_real_vector(&mut self, label: &str) -> crate::Result<Vec<f64>> {
        let size = self.read_count(label)?;
        if size > MAX_SERIALIZED_VECTOR_ITEMS {
            return Err(DzetaError::format(format!("model vector is too large: {label}")));
        }
        let item_bytes = self.real_width;
        if size > self.remaining() / item_bytes {
            self.failed = true;
            return Err(DzetaError::format(format!(
                "truncated model vector: {label}"
            )));
        }
        let mut values = Vec::with_capacity(size);
        for _ in 0..size {
            values.push(self.read_real());
        }
        if self.failed {
            return Err(DzetaError::format(format!(
                "truncated model vector: {label}"
            )));
        }
        Ok(values)
    }

    fn read_scalar_u64_vector(&mut self, label: &str) -> crate::Result<Vec<u64>> {
        let size = self.read_count(label)?;
        if size > MAX_SERIALIZED_VECTOR_ITEMS {
            return Err(DzetaError::format(format!("model vector is too large: {label}")));
        }
        if size > self.remaining() / 8 {
            self.failed = true;
            return Err(DzetaError::format(format!(
                "truncated model vector: {label}"
            )));
        }
        let mut values = Vec::with_capacity(size);
        for _ in 0..size {
            let Some(raw) = self.take(8) else {
                values.push(0);
                continue;
            };
            values.push(u64::from_le_bytes(raw.try_into().expect("8 bytes")));
        }
        if self.failed {
            return Err(DzetaError::format(format!(
                "truncated model vector: {label}"
            )));
        }
        Ok(values)
    }

    fn read_complex_vector(&mut self, label: &str) -> crate::Result<Vec<Cx>> {
        let size = self.read_count(label)?;
        if size > MAX_SERIALIZED_VECTOR_ITEMS {
            return Err(DzetaError::format(format!(
                "model complex vector is too large: {label}"
            )));
        }
        let item_bytes = self.real_width * 2;
        if size > self.remaining() / item_bytes {
            self.failed = true;
            return Err(DzetaError::format(format!(
                "truncated model complex vector: {label}"
            )));
        }
        let mut values = Vec::with_capacity(size);
        for _ in 0..size {
            let re = self.read_real();
            let im = self.read_real();
            values.push(Cx::new(re, im));
        }
        if self.failed {
            return Err(DzetaError::format(format!(
                "truncated model complex vector: {label}"
            )));
        }
        Ok(values)
    }

    fn read_quantized_complex_vector(&mut self, label: &str) -> crate::Result<Vec<Cx>> {
        let size = self.read_count(label)?;
        if size > MAX_SERIALIZED_VECTOR_ITEMS {
            return Err(DzetaError::format(format!(
                "model complex vector is too large: {label}"
            )));
        }
        let scale = self.read_f32_pod();
        // A short read leaves scale at 0.0, which passes the reference check;
        // the payload read below then reports the truncation.
        if !scale.is_finite() || scale < 0.0 {
            return Err(DzetaError::format(format!(
                "model quantization scale invalid: {label}"
            )));
        }
        if size > self.remaining() / 4 {
            self.failed = true;
            return Err(DzetaError::format(format!(
                "truncated model complex vector: {label}"
            )));
        }
        let mut values = Vec::with_capacity(size);
        for _ in 0..size {
            let re = self.read_i16_pod();
            let im = self.read_i16_pod();
            values.push(Cx::new(dequantize(re, scale), dequantize(im, scale)));
        }
        if self.failed {
            return Err(DzetaError::format(format!(
                "truncated model complex vector: {label}"
            )));
        }
        Ok(values)
    }

    fn read_quantized_real_vector(&mut self, label: &str) -> crate::Result<Vec<f64>> {
        let size = self.read_count(label)?;
        if size > MAX_SERIALIZED_VECTOR_ITEMS {
            return Err(DzetaError::format(format!("model vector is too large: {label}")));
        }
        let scale = self.read_f32_pod();
        if !scale.is_finite() || scale < 0.0 {
            return Err(DzetaError::format(format!(
                "model quantization scale invalid: {label}"
            )));
        }
        if size > self.remaining() / 2 {
            self.failed = true;
            return Err(DzetaError::format(format!(
                "truncated model vector: {label}"
            )));
        }
        let mut values = Vec::with_capacity(size);
        for _ in 0..size {
            values.push(dequantize(self.read_i16_pod(), scale));
        }
        if self.failed {
            return Err(DzetaError::format(format!(
                "truncated model vector: {label}"
            )));
        }
        Ok(values)
    }
}

// ---- records -----------------------------------------------------------

fn write_context_prototype(
    out: &mut Vec<u8>,
    prototype: &ContextPrototype,
    compact: bool,
    real_width: usize,
) {
    let put_complex = |out: &mut Vec<u8>, values: &[Cx]| {
        if compact {
            write_quantized_complex_vector(out, values);
        } else {
            write_complex_vector(out, values, real_width);
        }
    };
    let put_real = |out: &mut Vec<u8>, values: &[f64]| {
        if compact {
            write_quantized_real_vector(out, values);
        } else {
            write_real_vector(out, values, real_width);
        }
    };
    put_complex(out, &prototype.key);
    put_complex(out, &prototype.query);
    put_complex(out, &prototype.transition);
    put_real(out, &prototype.padic_signature);
    put_real(out, &prototype.query_padic_signature);
    put_complex(out, &prototype.negative_key);
    put_real(out, &prototype.negative_padic_signature);
    write_scalar_u64_vector(out, &prototype.context_tail);
    write_real(out, prototype.error_ema, real_width);
    write_count(out, prototype.observations);
}

fn write_token_oscillator(
    out: &mut Vec<u8>,
    oscillator: &TokenOscillator,
    compact: bool,
    real_width: usize,
) {
    let put_complex = |out: &mut Vec<u8>, values: &[Cx]| {
        if compact {
            write_quantized_complex_vector(out, values);
        } else {
            write_complex_vector(out, values, real_width);
        }
    };
    let put_real = |out: &mut Vec<u8>, values: &[f64]| {
        if compact {
            write_quantized_real_vector(out, values);
        } else {
            write_real_vector(out, values, real_width);
        }
    };
    write_string(out, &oscillator.token);
    // Note the order: query before key (reference `write_token_oscillator`).
    put_complex(out, &oscillator.query);
    put_complex(out, &oscillator.key);
    put_complex(out, &oscillator.transition);
    put_real(out, &oscillator.padic_signature);
    put_real(out, &oscillator.query_padic_signature);
    put_complex(out, &oscillator.negative_key);
    put_real(out, &oscillator.negative_padic_signature);
    write_real(out, oscillator.strength, real_width);
    write_real(out, oscillator.error_ema, real_width);
    write_count(out, oscillator.observations);
    write_count(out, oscillator.prototypes.len());
    for prototype in &oscillator.prototypes {
        write_context_prototype(out, prototype, compact, real_width);
    }
}

fn require_dimension(size: usize, expected: usize, label: &str) -> crate::Result<()> {
    if size != expected {
        return Err(DzetaError::format(format!(
            "model dimension mismatch in {label}"
        )));
    }
    Ok(())
}

fn read_context_prototype(
    input: &mut ModelReader<'_>,
    quantized: bool,
    dim: usize,
) -> crate::Result<ContextPrototype> {
    let get_complex = |input: &mut ModelReader<'_>, label: &str| {
        if quantized {
            input.read_quantized_complex_vector(label)
        } else {
            input.read_complex_vector(label)
        }
    };
    let get_real = |input: &mut ModelReader<'_>, label: &str| {
        if quantized {
            input.read_quantized_real_vector(label)
        } else {
            input.read_real_vector(label)
        }
    };
    let prototype = ContextPrototype {
        key: get_complex(input, "prototype.key")?,
        query: get_complex(input, "prototype.query")?,
        transition: get_complex(input, "prototype.transition")?,
        padic_signature: get_real(input, "prototype.padic_signature")?,
        query_padic_signature: get_real(input, "prototype.query_padic_signature")?,
        negative_key: get_complex(input, "prototype.negative_key")?,
        negative_padic_signature: get_real(input, "prototype.negative_padic_signature")?,
        context_tail: input.read_scalar_u64_vector("prototype.context_tail")?,
        error_ema: input.read_real(),
        observations: input.read_count("prototype.observations")?,
    };
    require_dimension(prototype.key.len(), dim, "prototype.key")?;
    require_dimension(prototype.query.len(), dim, "prototype.query")?;
    require_dimension(prototype.transition.len(), dim, "prototype.transition")?;
    require_dimension(prototype.padic_signature.len(), dim, "prototype.padic_signature")?;
    require_dimension(
        prototype.query_padic_signature.len(),
        dim,
        "prototype.query_padic_signature",
    )?;
    require_dimension(prototype.negative_key.len(), dim, "prototype.negative_key")?;
    require_dimension(
        prototype.negative_padic_signature.len(),
        dim,
        "prototype.negative_padic_signature",
    )?;
    Ok(prototype)
}

fn read_token_oscillator(
    input: &mut ModelReader<'_>,
    quantized: bool,
    dim: usize,
) -> crate::Result<TokenOscillator> {
    let get_complex = |input: &mut ModelReader<'_>, label: &str| {
        if quantized {
            input.read_quantized_complex_vector(label)
        } else {
            input.read_complex_vector(label)
        }
    };
    let get_real = |input: &mut ModelReader<'_>, label: &str| {
        if quantized {
            input.read_quantized_real_vector(label)
        } else {
            input.read_real_vector(label)
        }
    };
    let token = input.read_string("oscillator.token")?;
    let query = get_complex(input, "oscillator.query")?;
    let key = get_complex(input, "oscillator.key")?;
    let transition = get_complex(input, "oscillator.transition")?;
    let padic_signature = get_real(input, "oscillator.padic_signature")?;
    let query_padic_signature = get_real(input, "oscillator.query_padic_signature")?;
    let negative_key = get_complex(input, "oscillator.negative_key")?;
    let negative_padic_signature = get_real(input, "oscillator.negative_padic_signature")?;
    let strength = input.read_real();
    let error_ema = input.read_real();
    let observations = input.read_count("oscillator.observations")?;
    let prototype_count = input.read_count("oscillator.prototypes")?;
    if prototype_count > MAX_PROTOTYPES_PER_TOKEN {
        return Err(DzetaError::format(format!(
            "model has too many prototypes for token: {token}"
        )));
    }
    let mut prototypes = Vec::with_capacity(prototype_count.min(MAX_PROTOTYPES_PER_TOKEN));
    for _ in 0..prototype_count {
        prototypes.push(read_context_prototype(input, quantized, dim)?);
    }
    require_dimension(query.len(), dim, "oscillator.query")?;
    require_dimension(key.len(), dim, "oscillator.key")?;
    require_dimension(transition.len(), dim, "oscillator.transition")?;
    require_dimension(padic_signature.len(), dim, "oscillator.padic_signature")?;
    require_dimension(
        query_padic_signature.len(),
        dim,
        "oscillator.query_padic_signature",
    )?;
    require_dimension(negative_key.len(), dim, "oscillator.negative_key")?;
    require_dimension(
        negative_padic_signature.len(),
        dim,
        "oscillator.negative_padic_signature",
    )?;
    Ok(TokenOscillator {
        token,
        query,
        key,
        transition,
        padic_signature,
        query_padic_signature,
        negative_key,
        negative_padic_signature,
        strength,
        error_ema,
        observations,
        prototypes,
    })
}

// ---- Field methods -----------------------------------------------------

impl super::Field {
    /// Writes the model to `path` with [`Field::model_real_width`].
    /// `compact` selects v3 (int16 max-abs quantization).
    pub fn save_model(&self, path: &str, compact: bool) -> crate::Result<()> {
        let mut out = Vec::new();
        self.write_model(&mut out, compact);
        Self::write_model_bytes(path, &out)
    }

    /// Same, with an explicit `long double` width on disk: 8 (MSVC `f64`) or
    /// 16 (GCC/MinGW x87 extended).
    pub fn save_model_with_width(
        &self,
        path: &str,
        compact: bool,
        real_width: usize,
    ) -> crate::Result<()> {
        validate_real_width(real_width)?;
        let mut out = Vec::new();
        self.write_model_with_width(&mut out, compact, real_width);
        Self::write_model_bytes(path, &out)
    }

    /// One `File::create` + one `write_all` for the whole payload.
    fn write_model_bytes(path: &str, bytes: &[u8]) -> crate::Result<()> {
        let mut file = File::create(path)
            .map_err(|error| DzetaError::io(format!("cannot open model for write: {path}"), error))?;
        file.write_all(bytes)
            .and_then(|()| file.flush())
            .map_err(|error| DzetaError::io(format!("failed to write model: {path}"), error))
    }

    /// Loads a v2 or v3 model, auto-detecting version and real width.
    pub fn load_model(&mut self, path: &str) -> crate::Result<()> {
        // Loaded tensors replace everything: invalidate the GPU cache.
        self.revision = self.revision.wrapping_add(1);
        let mut file = File::open(path)
            .map_err(|error| DzetaError::io(format!("cannot open model for read: {path}"), error))?;
        let mut bytes = Vec::new();
        file.read_to_end(&mut bytes)
            .map_err(|error| DzetaError::io(format!("failed to read model: {path}"), error))?;
        self.read_model(&bytes)
    }

    /// Serializes into `bytes` (one buffer, one write syscall on save).
    pub(crate) fn write_model(&self, bytes: &mut Vec<u8>, compact: bool) {
        self.write_model_with_width(bytes, compact, self.model_real_width);
    }

    pub(crate) fn write_model_with_width(
        &self,
        bytes: &mut Vec<u8>,
        compact: bool,
        real_width: usize,
    ) {
        write_string(bytes, MODEL_MAGIC);
        write_u32(
            bytes,
            if compact {
                MODEL_VERSION_COMPACT
            } else {
                MODEL_VERSION
            },
        );
        if compact {
            bytes.push(QUANT_SCHEME_INT16_MAXABS);
        }
        write_count(bytes, self.max_osc);
        write_count(bytes, self.dim);
        write_count(bytes, self.thread_count);
        write_count(bytes, self.parallel_min_dimensions);
        write_real(bytes, self.learning_rate, real_width);
        write_real(bytes, self.generation_temperature, real_width);
        write_real(bytes, self.contrastive_rate, real_width);
        write_real(bytes, self.contrastive_margin, real_width);
        write_real(bytes, self.contrastive_strength, real_width);
        write_real(bytes, self.update_probability, real_width);
        write_real(bytes, self.update_noise, real_width);
        write_real(bytes, self.random_init_scale, real_width);
        write_real(bytes, self.dimension_interference, real_width);
        write_count(bytes, self.max_prototypes_per_token);
        write_count(bytes, self.max_hard_negatives);
        write_count(bytes, self.max_context_tokens);
        write_count(bytes, self.contrastive_period);
        write_count(bytes, self.total_observations);
        write_count(bytes, self.contrastive_updates);
        write_count(bytes, self.loss_updates);
        write_real(bytes, self.loss_ema, real_width);

        write_string(bytes, &self.rng.write_state());

        write_count(bytes, self.oscs.len());
        for oscillator in &self.oscs {
            write_token_oscillator(bytes, oscillator, compact, real_width);
        }

        write_string(bytes, SCORING_TRAILER_MAGIC);
        write_real(bytes, self.contrast_beta, real_width);
        write_real(bytes, self.contrast_floor, real_width);
        write_real(bytes, self.surprise_floor, real_width);
    }

    /// Parses a model payload, replacing all learned state on success.
    pub(crate) fn read_model(&mut self, bytes: &[u8]) -> crate::Result<()> {
        let mut input = ModelReader::new(bytes);
        let magic = input.read_string("model.magic")?;
        let version = input.read_u32_pod();
        if magic != MODEL_MAGIC {
            return Err(DzetaError::format("not a dzeta oscillator model"));
        }
        if version == 0 || version > MODEL_VERSION_COMPACT {
            return Err(DzetaError::format(
                "unsupported dzeta oscillator model version",
            ));
        }
        let quantized = version >= MODEL_VERSION_COMPACT;
        if quantized {
            let scheme = input.read_u8_pod();
            if input.failed || scheme != QUANT_SCHEME_INT16_MAXABS {
                return Err(DzetaError::format(
                    "unsupported dzeta model quantization scheme",
                ));
            }
        }

        self.max_osc = input.read_count("max_osc")?.max(128);
        self.dim = input.read_count("dimensions")?.max(16);
        self.thread_count = input.read_count("thread_count")?.max(1);
        self.parallel_min_dimensions = input.read_count("parallel_min_dimensions")?.max(1);

        // Everything before the knobs is width-neutral; probe from here.
        input.real_width = detect_real_width(bytes, input.pos);
        self.model_real_width = input.real_width;

        self.learning_rate = input.read_real();
        self.generation_temperature = input.read_real();
        self.contrastive_rate = input.read_real();
        self.contrastive_margin = input.read_real();
        self.contrastive_strength = input.read_real();
        self.update_probability = input.read_real();
        self.update_noise = input.read_real();
        self.random_init_scale = input.read_real();
        self.dimension_interference = if version >= 2 { input.read_real() } else { 0.0 };
        self.max_prototypes_per_token = input.read_count("max_prototypes_per_token")?.max(1);
        self.max_hard_negatives = input.read_count("max_hard_negatives")?.max(1);
        self.max_context_tokens = input.read_count("max_context_tokens")?.max(1);
        self.contrastive_period = input.read_count("contrastive_period")?.max(1);
        self.total_observations = input.read_count("total_observations")?;
        self.contrastive_updates = input.read_count("contrastive_updates")?;
        self.loss_updates = input.read_count("loss_updates")?;
        self.loss_ema = input.read_real();

        let rng_state = input.read_string("rng_state")?;
        self.rng = Mt19937_64::parse_state(&rng_state)
            .unwrap_or_else(|| Mt19937_64::new(entropy_seed()));

        self.initialize_spectral_basis();
        self.initialize_seed_projection(64);

        let oscillator_count = input.read_count("oscillators")?;
        if oscillator_count > self.max_osc {
            self.max_osc = oscillator_count;
        }
        self.oscs.clear();
        self.token_index.clear();
        self.oscs.reserve(oscillator_count.min(OSCILLATOR_RESERVE_CAP));
        for _ in 0..oscillator_count {
            let oscillator = read_token_oscillator(&mut input, quantized, self.dim)?;
            if oscillator.token.is_empty() {
                return Err(DzetaError::format("model contains an empty token"));
            }
            if self.token_index.contains_key(&oscillator.token) {
                return Err(DzetaError::format(format!(
                    "model contains a duplicate token: {}",
                    oscillator.token
                )));
            }
            self.token_index.insert(oscillator.token.clone(), self.oscs.len());
            self.oscs.push(oscillator);
        }

        self.contrast_beta = super::DEFAULT_CONTRAST_BETA;
        self.contrast_floor = super::DEFAULT_CONTRAST_FLOOR;
        self.surprise_floor = super::DEFAULT_SURPRISE_FLOOR;
        if input.remaining() > 0 {
            let trailer = input.read_string("scoring_trailer")?;
            if trailer != SCORING_TRAILER_MAGIC {
                return Err(DzetaError::format("unknown dzeta model trailer"));
            }
            let beta = input.read_real();
            let floor = input.read_real();
            let surprise = input.read_real();
            if input.failed {
                return Err(DzetaError::format("truncated dzeta scoring trailer"));
            }
            self.contrast_beta = beta.clamp(0.0, 2.0);
            self.contrast_floor = floor.clamp(0.0, 1.0);
            self.surprise_floor = surprise.clamp(0.05, 1.0);
        }
        Ok(())
    }
}

fn validate_real_width(real_width: usize) -> crate::Result<()> {
    if real_width == REAL_WIDTH_F64 || real_width == REAL_WIDTH_X87 {
        Ok(())
    } else {
        Err(DzetaError::invalid(format!(
            "unsupported model real width: {real_width}"
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::Field;

    const WIDTHS: [usize; 2] = [REAL_WIDTH_F64, REAL_WIDTH_X87];

    /// Temporary model path, unique per test and process, removed on drop.
    struct TempModel {
        path: std::path::PathBuf,
    }

    impl TempModel {
        fn new(tag: &str) -> Self {
            let nanos = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            let mut path = std::env::temp_dir();
            path.push(format!(
                "dzeta-persist-{tag}-{}-{nanos}.dzeta.bin",
                std::process::id()
            ));
            TempModel { path }
        }

        fn as_str(&self) -> &str {
            self.path.to_str().expect("utf-8 temp path")
        }
    }

    impl Drop for TempModel {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.path);
        }
    }

    fn filled_complex(dim: usize, index: usize, offset: f64, scale: f64) -> Vec<Cx> {
        (0..dim)
            .map(|z| {
                let t = (z as f64) * 0.017_3 + (index as f64) * 0.41 + offset;
                Cx::new(t.sin() * scale, (t * 1.7).cos() * scale)
            })
            .collect()
    }

    fn filled_real(dim: usize, index: usize, offset: f64, scale: f64) -> Vec<f64> {
        (0..dim)
            .map(|z| {
                let t = (z as f64) * 0.013_7 + (index as f64) * 0.23 + offset;
                t.sin() * scale
            })
            .collect()
    }

    fn prototype_for(dim: usize, index: usize, shift: f64) -> ContextPrototype {
        ContextPrototype {
            key: filled_complex(dim, index, shift, 0.9),
            query: filled_complex(dim, index, shift + 0.5, 0.7),
            transition: filled_complex(dim, index, shift + 1.0, 0.4),
            padic_signature: filled_real(dim, index, shift, 0.35),
            query_padic_signature: filled_real(dim, index, shift + 0.2, 0.25),
            negative_key: filled_complex(dim, index, shift + 2.0, 0.15),
            negative_padic_signature: filled_real(dim, index, shift + 3.0, 0.05),
            context_tail: vec![0xDEAD_BEEF_u64, index as u64 + 7, 11],
            error_ema: 0.5 + shift,
            observations: 3 + index,
        }
    }

    /// `learn` is not ported yet, so oscillators get their payload by hand:
    /// persistence has to survive real, non-blank vectors, not just zeros.
    fn populated_field(dim: usize) -> Field {
        let mut field = Field::new(4096, dim, 11);
        field.embed("alpha beta gamma delta alpha beta");
        assert_eq!(field.size(), 4);
        for (index, oscillator) in field.oscs.iter_mut().enumerate() {
            oscillator.key = filled_complex(dim, index, 0.0, 0.8);
            oscillator.query = filled_complex(dim, index, 0.3, 0.6);
            oscillator.transition = filled_complex(dim, index, 0.6, 0.3);
            oscillator.padic_signature = filled_real(dim, index, 0.0, 0.4);
            oscillator.query_padic_signature = filled_real(dim, index, 0.4, 0.2);
            oscillator.negative_key = filled_complex(dim, index, 1.2, 0.1);
            oscillator.negative_padic_signature = filled_real(dim, index, 1.6, 0.05);
            oscillator.strength = 0.5 + index as f64 * 0.1;
            oscillator.error_ema = 0.25 + index as f64 * 0.05;
            oscillator.observations = 10 + index;
            oscillator.prototypes = vec![
                prototype_for(dim, index, 0.0),
                prototype_for(dim, index, 0.9),
            ];
        }
        field.learning_rate = 0.41;
        field.generation_temperature = 0.12;
        field.contrastive_rate = 0.09;
        field.contrastive_margin = 0.55;
        field.contrastive_strength = 0.66;
        field.update_probability = 0.75;
        field.update_noise = 0.03;
        field.random_init_scale = 0.02;
        field.dimension_interference = 0.04;
        field.max_prototypes_per_token = 6;
        field.max_hard_negatives = 3;
        field.max_context_tokens = 40;
        field.contrastive_period = 5;
        field.total_observations = 1234;
        field.contrastive_updates = 77;
        field.loss_updates = 41;
        field.loss_ema = 0.375;
        field.contrast_beta = 1.4;
        field.contrast_floor = 0.2;
        field.surprise_floor = 0.3;
        field.max_osc = 512;
        field.parallel_min_dimensions = 512;
        field.thread_count = 3;
        field
    }

    fn assert_knobs_equal(source: &Field, loaded: &Field) {
        assert_eq!(source.max_osc, loaded.max_osc);
        assert_eq!(source.dim, loaded.dim);
        assert_eq!(source.thread_count, loaded.thread_count);
        assert_eq!(source.parallel_min_dimensions, loaded.parallel_min_dimensions);
        assert_eq!(source.learning_rate, loaded.learning_rate);
        assert_eq!(source.generation_temperature, loaded.generation_temperature);
        assert_eq!(source.contrastive_rate, loaded.contrastive_rate);
        assert_eq!(source.contrastive_margin, loaded.contrastive_margin);
        assert_eq!(source.contrastive_strength, loaded.contrastive_strength);
        assert_eq!(source.update_probability, loaded.update_probability);
        assert_eq!(source.update_noise, loaded.update_noise);
        assert_eq!(source.random_init_scale, loaded.random_init_scale);
        assert_eq!(source.dimension_interference, loaded.dimension_interference);
        assert_eq!(
            source.max_prototypes_per_token,
            loaded.max_prototypes_per_token
        );
        assert_eq!(source.max_hard_negatives, loaded.max_hard_negatives);
        assert_eq!(source.max_context_tokens, loaded.max_context_tokens);
        assert_eq!(source.contrastive_period, loaded.contrastive_period);
        assert_eq!(source.total_observations, loaded.total_observations);
        assert_eq!(source.contrastive_updates, loaded.contrastive_updates);
        assert_eq!(source.loss_updates, loaded.loss_updates);
        assert_eq!(source.loss_ema, loaded.loss_ema);
        assert_eq!(source.contrast_beta, loaded.contrast_beta);
        assert_eq!(source.contrast_floor, loaded.contrast_floor);
        assert_eq!(source.surprise_floor, loaded.surprise_floor);
    }

    fn magic_offset() -> usize {
        8
    }

    fn version_offset() -> usize {
        8 + MODEL_MAGIC.len()
    }

    /// `max_osc` starts right after the header (u64).
    fn max_osc_offset(compact: bool) -> usize {
        version_offset() + 4 + usize::from(compact)
    }

    fn dim_offset(compact: bool) -> usize {
        max_osc_offset(compact) + 8
    }

    fn trailer_offset(length: usize, real_width: usize) -> usize {
        length - (8 + SCORING_TRAILER_MAGIC.len() + 3 * real_width)
    }

    fn patch_u32(bytes: &mut [u8], offset: usize, value: u32) {
        bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    }

    #[test]
    fn x87_encoding_matches_the_reference_bytes() {
        // 0.32 as written by the MinGW C++ build of the reference.
        let encoded = f64_to_f80(0.32);
        assert_eq!(
            encoded,
            [
                0x00, 0xD8, 0xA3, 0x70, 0x3D, 0x0A, 0xD7, 0xA3, // mantissa (LE)
                0xFD, 0x3F, // sign 0, exponent 0x3FFD
                0, 0, 0, 0, 0, 0,
            ]
        );
        assert_eq!(f80_to_f64(&encoded), 0.32);
    }

    #[test]
    fn x87_round_trips_every_float_class() {
        for value in [
            0.0,
            -0.0,
            1.0,
            -1.0,
            0.5,
            1.25,
            -2.75,
            1.0e-300,
            f64::MIN_POSITIVE,
            f64::from_bits(1), // smallest f64 subnormal
            f64::MAX,
            1.0 / 3.0,
        ] {
            let decoded = f80_to_f64(&f64_to_f80(value));
            assert_eq!(decoded, value, "value {value:e}");
        }
        assert_eq!(f80_to_f64(&f64_to_f80(f64::INFINITY)), f64::INFINITY);
        assert_eq!(
            f80_to_f64(&f64_to_f80(f64::NEG_INFINITY)),
            f64::NEG_INFINITY
        );
        assert!(f80_to_f64(&f64_to_f80(f64::NAN)).is_nan());
        // +0.0 is all-zero bytes (an initialised x87 register); -0.0 keeps its
        // sign bit, exactly as `static_cast<long double>(-0.0)` does.
        assert_eq!(f64_to_f80(0.0), [0u8; 16]);
        let negative_zero = f64_to_f80(-0.0);
        assert_eq!(&negative_zero[8..10], &0x8000u16.to_le_bytes());
        assert!(f80_to_f64(&negative_zero).is_sign_negative());
    }

    #[test]
    fn round_trip_v2_preserves_every_field_for_both_widths() {
        let source = populated_field(64);
        for width in WIDTHS {
            let file = TempModel::new(&format!("v2-{width}"));
            source
                .save_model_with_width(file.as_str(), false, width)
                .expect("save v2");

            // Load into a differently sized field: the file replaces all of it.
            let mut loaded = Field::new(1, 16, 99);
            loaded.load_model(file.as_str()).expect("load v2");

            assert_eq!(loaded.model_real_width, width, "detected width");
            assert_knobs_equal(&source, &loaded);
            assert_eq!(source.oscs, loaded.oscs, "width {width}");
            assert_eq!(source.token_index, loaded.token_index);
            assert_eq!(source.rng.write_state(), loaded.rng.write_state());
            assert_eq!(source.steps, loaded.steps);
            assert_eq!(source.zeta_basis, loaded.zeta_basis);
            assert_eq!(source.seed_primes, loaded.seed_primes);
            for (token, index) in &loaded.token_index {
                assert_eq!(loaded.oscs[*index].token, *token);
            }
        }
    }

    #[test]
    fn save_model_honours_the_detected_width() {
        let source = populated_field(32);
        let eight = TempModel::new("width-8");
        source
            .save_model_with_width(eight.as_str(), false, REAL_WIDTH_F64)
            .expect("save 8");
        let mut loaded = Field::new(16, 16, 3);
        loaded.load_model(eight.as_str()).expect("load 8");
        assert_eq!(loaded.model_real_width, REAL_WIDTH_F64);

        // Re-saving without an explicit width keeps the 8-byte layout.
        let again = TempModel::new("width-8-again");
        loaded.save_model(again.as_str(), false).expect("re-save");
        let mut reloaded = Field::new(16, 16, 4);
        reloaded.load_model(again.as_str()).expect("reload");
        assert_eq!(reloaded.model_real_width, REAL_WIDTH_F64);
        assert_eq!(reloaded.oscs, loaded.oscs);

        // A fresh field defaults to the 16-byte x87 layout.
        assert_eq!(source.model_real_width, REAL_WIDTH_X87);
        let wide = TempModel::new("width-16");
        source.save_model(wide.as_str(), true).expect("save 16");
        let mut wide_loaded = Field::new(16, 16, 5);
        wide_loaded.load_model(wide.as_str()).expect("load 16");
        assert_eq!(wide_loaded.model_real_width, REAL_WIDTH_X87);
    }

    #[test]
    fn unsupported_real_width_is_rejected() {
        let source = populated_field(16);
        let file = TempModel::new("width-bad");
        let error = source
            .save_model_with_width(file.as_str(), false, 10)
            .expect_err("width 10 is not a long double");
        assert!(
            matches!(error, DzetaError::Invalid(ref message) if message == "unsupported model real width: 10"),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn round_trip_v3_quantization_error_stays_under_scale() {
        let source = populated_field(64);
        for width in WIDTHS {
            let file = TempModel::new(&format!("v3-{width}"));
            source
                .save_model_with_width(file.as_str(), true, width)
                .expect("save v3");

            let mut loaded = Field::new(1, 16, 99);
            loaded.load_model(file.as_str()).expect("load v3");

            assert_eq!(loaded.model_real_width, width);
            assert_knobs_equal(&source, &loaded);
            assert_eq!(source.oscs.len(), loaded.oscs.len());
            assert_eq!(source.rng.write_state(), loaded.rng.write_state());

            let mut checked = 0usize;
            let mut assert_vector = |source: &[Cx], loaded: &[Cx], label: &str| {
                assert_eq!(source.len(), loaded.len(), "{label} length");
                let max_abs = source
                    .iter()
                    .flat_map(|value| [value.re.abs(), value.im.abs()])
                    .filter(|magnitude| magnitude.is_finite())
                    .fold(0.0f64, f64::max);
                let scale = if max_abs > 0.0 {
                    f64::from(complex_scale(source))
                } else {
                    0.0
                };
                for (a, b) in source.iter().zip(loaded.iter()) {
                    let error = (a.re - b.re).abs().max((a.im - b.im).abs());
                    assert!(
                        error <= scale + 1e-12,
                        "{label}: error {error} exceeds scale {scale}"
                    );
                    // The relative bound the port contract asks for.
                    assert!(
                        error <= 1e-3 * max_abs.max(1.0),
                        "{label}: {error} too large"
                    );
                    checked += 1;
                }
            };
            for (source_osc, loaded_osc) in source.oscs.iter().zip(loaded.oscs.iter()) {
                assert_vector(&source_osc.key, &loaded_osc.key, "oscillator.key");
                assert_vector(&source_osc.query, &loaded_osc.query, "oscillator.query");
                assert_vector(
                    &source_osc.transition,
                    &loaded_osc.transition,
                    "oscillator.transition",
                );
                assert_vector(
                    &source_osc.negative_key,
                    &loaded_osc.negative_key,
                    "oscillator.negative_key",
                );
                for (source_proto, loaded_proto) in
                    source_osc.prototypes.iter().zip(loaded_osc.prototypes.iter())
                {
                    assert_vector(&source_proto.key, &loaded_proto.key, "prototype.key");
                    assert_vector(&source_proto.query, &loaded_proto.query, "prototype.query");
                    assert_vector(
                        &source_proto.negative_key,
                        &loaded_proto.negative_key,
                        "prototype.negative_key",
                    );
                }
                // Real vectors share the same grid, and the exact tail survives.
                let real_vector_scale = f64::from(real_scale(&source_osc.padic_signature));
                for (source_real, loaded_real) in source_osc
                    .padic_signature
                    .iter()
                    .zip(loaded_osc.padic_signature.iter())
                {
                    let error = (source_real - loaded_real).abs();
                    assert!(error <= real_vector_scale + 1e-12, "padic error {error}");
                }
                assert_eq!(
                    source_osc.prototypes[0].context_tail,
                    loaded_osc.prototypes[0].context_tail
                );
                // Scalars are not quantized even in v3.
                assert_eq!(source_osc.strength, loaded_osc.strength);
                assert_eq!(
                    source_osc.prototypes[0].error_ema,
                    loaded_osc.prototypes[0].error_ema
                );
            }
            assert!(checked > 0);
        }
    }

    #[test]
    fn wrong_magic_is_rejected() {
        let field = populated_field(32);
        let mut bytes = Vec::new();
        field.write_model_with_width(&mut bytes, false, REAL_WIDTH_X87);
        bytes[magic_offset()] = b'X';
        let mut loaded = Field::new(16, 16, 3);
        let error = loaded.read_model(&bytes).expect_err("magic must be checked");
        assert!(
            matches!(error, DzetaError::Format(ref message) if message == "not a dzeta oscillator model"),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn unsupported_version_is_rejected() {
        let field = populated_field(32);
        let mut bytes = Vec::new();
        field.write_model(&mut bytes, false);
        patch_u32(&mut bytes, version_offset(), 4);
        let mut loaded = Field::new(16, 16, 3);
        let error = loaded.read_model(&bytes).expect_err("version 4 is unknown");
        assert!(
            matches!(error, DzetaError::Format(ref message) if message == "unsupported dzeta oscillator model version"),
            "unexpected error: {error}"
        );

        patch_u32(&mut bytes, version_offset(), 0);
        let error = loaded.read_model(&bytes).expect_err("version 0 is invalid");
        assert!(matches!(error, DzetaError::Format(_)));
    }

    #[test]
    fn unsupported_quantization_scheme_is_rejected() {
        let field = populated_field(32);
        let mut bytes = Vec::new();
        field.write_model(&mut bytes, true);
        // Scheme tag sits right after the version word.
        bytes[version_offset() + 4] = 0;
        let mut loaded = Field::new(16, 16, 3);
        let error = loaded.read_model(&bytes).expect_err("scheme 0 is reserved");
        assert!(
            matches!(error, DzetaError::Format(ref message) if message == "unsupported dzeta model quantization scheme"),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn truncated_payload_is_rejected() {
        let field = populated_field(32);
        for width in WIDTHS {
            let mut bytes = Vec::new();
            field.write_model_with_width(&mut bytes, false, width);
            for cut in [
                4,
                version_offset() + 2,
                max_osc_offset(false),
                bytes.len() / 2,
                bytes.len() - width / 2,
            ] {
                let mut loaded = Field::new(16, 16, 3);
                let error = loaded
                    .read_model(&bytes[..cut])
                    .expect_err("truncated payload must fail");
                assert!(matches!(error, DzetaError::Format(_)), "cut {cut}: {error}");
            }

            // The last bytes belong to the trailer's last real.
            let mut loaded = Field::new(16, 16, 3);
            let error = loaded
                .read_model(&bytes[..bytes.len() - width / 2])
                .expect_err("truncated trailer must fail");
            assert!(
                matches!(error, DzetaError::Format(ref message) if message == "truncated dzeta scoring trailer"),
                "width {width}: {error}"
            );
        }
    }

    #[test]
    fn dimension_mismatch_is_rejected() {
        let field = populated_field(32);
        for compact in [false, true] {
            for width in WIDTHS {
                let mut bytes = Vec::new();
                field.write_model_with_width(&mut bytes, compact, width);
                let offset = dim_offset(compact);
                bytes[offset..offset + 8].copy_from_slice(&33u64.to_le_bytes());
                let mut loaded = Field::new(16, 16, 3);
                let error = loaded
                    .read_model(&bytes)
                    .expect_err("dim 33 vs payload 32 must fail");
                assert!(
                    matches!(error, DzetaError::Format(ref message) if message.starts_with("model dimension mismatch in ")),
                    "compact={compact}, width={width}: {error}"
                );
            }
        }
    }

    #[test]
    fn unknown_and_truncated_trailer_is_rejected() {
        let field = populated_field(32);
        for width in WIDTHS {
            let mut bytes = Vec::new();
            field.write_model_with_width(&mut bytes, false, width);
            let trailer_start = trailer_offset(bytes.len(), width);
            assert_eq!(
                &bytes[8 + trailer_start..8 + trailer_start + SCORING_TRAILER_MAGIC.len()],
                SCORING_TRAILER_MAGIC.as_bytes()
            );
            let mut patched = bytes.clone();
            patched[8 + trailer_start] = b'X';
            let mut loaded = Field::new(16, 16, 3);
            let error = loaded.read_model(&patched).expect_err("unknown trailer");
            assert!(
                matches!(error, DzetaError::Format(ref message) if message == "unknown dzeta model trailer"),
                "unexpected error: {error}"
            );

            // A model whose trailer is absent entirely loads with defaults.
            let mut stripped = bytes.clone();
            stripped.truncate(trailer_start);
            let mut loaded = Field::new(16, 16, 3);
            loaded.read_model(&stripped).expect("trailer is optional");
            assert_eq!(loaded.contrast_beta, super::super::DEFAULT_CONTRAST_BETA);
            assert_eq!(loaded.contrast_floor, super::super::DEFAULT_CONTRAST_FLOOR);
            assert_eq!(loaded.surprise_floor, super::super::DEFAULT_SURPRISE_FLOOR);
        }
    }

    #[test]
    fn trailer_values_are_clamped() {
        let mut source = populated_field(16);
        source.contrast_beta = 9.0;
        source.contrast_floor = 5.0;
        source.surprise_floor = 0.0;
        for width in WIDTHS {
            let mut bytes = Vec::new();
            source.write_model_with_width(&mut bytes, false, width);
            let mut loaded = Field::new(16, 16, 3);
            loaded.read_model(&bytes).expect("clamps instead of rejecting");
            assert_eq!(loaded.contrast_beta, 2.0);
            assert_eq!(loaded.contrast_floor, 1.0);
            assert_eq!(loaded.surprise_floor, 0.05);
        }
    }

    #[test]
    fn duplicate_and_empty_tokens_are_rejected() {
        let mut field = populated_field(16);
        let duplicate = field.oscs[0].clone();
        field.oscs.push(duplicate);
        let mut bytes = Vec::new();
        field.write_model(&mut bytes, false);
        let mut loaded = Field::new(16, 16, 3);
        let error = loaded.read_model(&bytes).expect_err("duplicate token");
        assert!(
            matches!(error, DzetaError::Format(ref message) if message.starts_with("model contains a duplicate token: ")),
            "unexpected error: {error}"
        );

        let mut field = populated_field(16);
        field.oscs[0].token.clear();
        field.oscs[0].prototypes.clear();
        let mut bytes = Vec::new();
        field.write_model(&mut bytes, false);
        let mut loaded = Field::new(16, 16, 3);
        let error = loaded.read_model(&bytes).expect_err("empty token");
        assert!(
            matches!(error, DzetaError::Format(ref message) if message == "model contains an empty token"),
            "unexpected error: {error}"
        );
    }

    /// Cross-language check against the 335 MB C++ v3 model shipped with the
    /// reference tree. Skipped (not failed) when that tree is absent.
    #[test]
    fn cross_language_v3_model_loads() {
        let path = r"C:\Users\PC MOD\Desktop\dzeta_work\dzeta-agi\benchmarks\models\dzeta_tinystories_v3.dzeta.bin";
        if !std::path::Path::new(path).exists() {
            eprintln!("skipping cross-language check: {path} not present");
            return;
        }
        let mut field = Field::new(16, 16, 3);
        field.load_model(path).expect("reference v3 model loads");

        // Header values decoded from the file by hand (see the byte table in
        // the module docs): a 16-byte x87 build, dim 2048.
        assert_eq!(field.model_real_width, REAL_WIDTH_X87);
        assert_eq!(field.max_osc, 65536);
        assert_eq!(field.dim, 2048);
        assert_eq!(field.thread_count, 20);
        assert_eq!(field.parallel_min_dimensions, 1);
        assert_eq!(field.learning_rate, 0.32);
        assert_eq!(field.generation_temperature, 0.08);
        assert_eq!(field.contrastive_rate, 0.08);
        assert_eq!(field.contrastive_margin, 0.62);
        assert_eq!(field.contrastive_strength, 0.74);
        assert_eq!(field.update_probability, 1.0);
        assert_eq!(field.update_noise, 0.0);
        assert_eq!(field.random_init_scale, 0.0);
        assert_eq!(field.dimension_interference, 0.25);
        assert_eq!(field.max_prototypes_per_token, 4);
        assert_eq!(field.max_hard_negatives, 4);
        assert_eq!(field.max_context_tokens, 24);
        assert_eq!(field.contrastive_period, 3);
        assert_eq!(field.total_observations, 173_862);
        assert_eq!(field.contrastive_updates, 231_814);
        assert_eq!(field.loss_updates, 173_862);
        assert!(field.size() > 0, "oscillators must be present");
        eprintln!(
            "loaded {} oscillators, dim {}, max_osc {}, real width {}, obs {}, loss_updates {}",
            field.size(),
            field.dim,
            field.max_osc,
            field.model_real_width,
            field.total_observations,
            field.loss_updates
        );

        // Byte-for-byte: a field carrying the same knobs must reproduce the
        // file's header region — magic through the last count, i.e. up to the
        // `loss_ema` real (offset 260, the first value the C++ wrote at a
        // precision f64 cannot re-encode exactly).
        let mut mirror = Field::new(65536, 2048, 1);
        mirror.thread_count = 20;
        mirror.parallel_min_dimensions = 1;
        mirror.dimension_interference = 0.25;
        mirror.total_observations = 173_862;
        mirror.contrastive_updates = 231_814;
        mirror.loss_updates = 173_862;
        let mut written = Vec::new();
        mirror.write_model(&mut written, true);
        let mut reference = vec![0u8; 260];
        File::open(path)
            .expect("reopen reference model")
            .read_exact(&mut reference)
            .expect("read reference header");
        assert_eq!(
            &written[..260],
            &reference[..260],
            "serialized header must match the C++ build byte for byte"
        );
        for oscillator in &field.oscs {
            assert_eq!(oscillator.key.len(), 2048);
            assert_eq!(oscillator.query.len(), 2048);
            assert_eq!(oscillator.transition.len(), 2048);
            assert_eq!(oscillator.padic_signature.len(), 2048);
            assert_eq!(oscillator.query_padic_signature.len(), 2048);
            assert_eq!(oscillator.negative_key.len(), 2048);
            assert_eq!(oscillator.negative_padic_signature.len(), 2048);
        }
    }
}
