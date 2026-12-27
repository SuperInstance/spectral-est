//! # Spectral Estimation
//!
//! Power spectral density estimation: periodogram, Welch, Bartlett and
//! autoregressive (Yule-Walker).
//!
//! All densities are for a sample rate of 1. For a sample rate `fs`, divide
//! them by `fs`. No mean is removed. The transform is a direct DFT, so its cost
//! grows with the square of the length, which is limited to [`MAX_LEN`].
//!
//! # Example
//!
//! ```
//! //! Basic example for `spectral-est`, from the README quick-start (verified as a doctest where the crate includes it).
//! #![allow(unused_variables, unused_mut)]
//!
//! use spectral_est::{periodogram, sine_wave, welch_psd};
//!
//! fn main() {
//!     let signal = sine_wave(50.0, 1024, 1000.0).unwrap();
//!     let psd = periodogram(&signal).unwrap();
//!     let welch = welch_psd(&signal, 256, 128).unwrap();
//!     assert_eq!(psd.len(), 513);
//!     assert_eq!(welch.len(), 129);
//!     println!("spectral-est basic example ok");
//! }
//! ```
//!

#![forbid(unsafe_code)]
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;

pub mod ar;
pub mod bartlett;
pub mod periodogram;
pub mod welch;
pub mod window;

pub use ar::yule_walker;
pub use bartlett::bartlett_psd;
pub use periodogram::periodogram;
pub use welch::welch_psd;

use std::fmt;

/// Longest transform, segment, AR order, spectrum or generated signal.
pub const MAX_LEN: usize = 1 << 16;

/// Why no estimate could be made.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// The input is empty.
    Empty,
    /// The input holds a NaN or an infinity.
    NotFinite,
    /// A length is above [`MAX_LEN`].
    TooLong,
    /// The signal is too short for the segment length or order.
    TooShort,
    /// A parameter is outside its range.
    BadParameter,
    /// The autocorrelation has no power or is not positive definite.
    Degenerate,
    /// The result does not fit in an `f64`.
    Overflow,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Error::Empty => "empty input",
            Error::NotFinite => "input is NaN or infinite",
            Error::TooLong => "length above the limit",
            Error::TooShort => "signal too short",
            Error::BadParameter => "parameter out of range",
            Error::Degenerate => "autocorrelation is zero or not positive definite",
            Error::Overflow => "result out of range",
        })
    }
}

impl std::error::Error for Error {}

pub(crate) fn check_input(x: &[f64]) -> Result<(), Error> {
    if x.is_empty() {
        Err(Error::Empty)
    } else if x.iter().any(|v| !v.is_finite()) {
        Err(Error::NotFinite)
    } else {
        Ok(())
    }
}

pub(crate) fn check_output(x: Vec<f64>) -> Result<Vec<f64>, Error> {
    if x.iter().all(|v| v.is_finite()) {
        Ok(x)
    } else {
        Err(Error::Overflow)
    }
}

/// Compute the Discrete Fourier Transform of a real signal.
/// Returns complex (real, imag) pairs for N/2+1 frequency bins.
pub fn dft(signal: &[f64]) -> Result<Vec<(f64, f64)>, Error> {
    check_input(signal)?;
    let n = signal.len();
    if n > MAX_LEN {
        return Err(Error::TooLong);
    }
    let table: Vec<(f64, f64)> = (0..n)
        .map(|i| (-2.0 * std::f64::consts::PI * i as f64 / n as f64).sin_cos())
        .collect();
    let out: Vec<(f64, f64)> = (0..n / 2 + 1)
        .map(|k| {
            let (mut re, mut im, mut i) = (0.0, 0.0, 0);
            for &x in signal {
                let (sin, cos) = table[i];
                re += x * cos;
                im += x * sin;
                i = (i + k) % n;
            }
            (re, im)
        })
        .collect();
    if out.iter().all(|(re, im)| re.is_finite() && im.is_finite()) {
        Ok(out)
    } else {
        Err(Error::Overflow)
    }
}

/// `|X|^2 / n` for each bin of a DFT of length `n`.
pub fn power_spectrum(dft_output: &[(f64, f64)], n: usize) -> Result<Vec<f64>, Error> {
    if dft_output.is_empty() || n == 0 {
        return Err(Error::Empty);
    }
    check_output(
        dft_output
            .iter()
            .map(|(re, im)| (re * re + im * im) / n as f64)
            .collect(),
    )
}

/// Doubles every bin that stands for a positive and a negative frequency:
/// all but zero and, for even `n`, the Nyquist bin.
pub(crate) fn one_sided(psd: &mut [f64], n: usize) {
    for v in psd.iter_mut().take(n.div_ceil(2)).skip(1) {
        *v *= 2.0;
    }
}

/// Convert power to dB, with a floor of -200 dB. NaN or negative power gives NaN.
pub fn power_to_db(power: f64) -> f64 {
    if power >= 0.0 {
        10.0 * power.max(1e-20).log10()
    } else {
        f64::NAN
    }
}

/// Generate a test signal: sine wave at given frequency.
pub fn sine_wave(freq: f64, n: usize, sample_rate: f64) -> Result<Vec<f64>, Error> {
    if n > MAX_LEN {
        return Err(Error::TooLong);
    }
    if !(freq.is_finite() && sample_rate.is_finite() && sample_rate > 0.0) {
        return Err(Error::BadParameter);
    }
    check_output(
        (0..n)
            .map(|t| (2.0 * std::f64::consts::PI * freq * t as f64 / sample_rate).sin())
            .collect(),
    )
}

/// Repeatable uniform noise in `[-amplitude, amplitude)`, for tests and demos.
pub fn white_noise(n: usize, amplitude: f64, seed: u64) -> Result<Vec<f64>, Error> {
    if n > MAX_LEN {
        return Err(Error::TooLong);
    }
    if !amplitude.is_finite() {
        return Err(Error::NotFinite);
    }
    let mut state = seed;
    Ok((0..n)
        .map(|_| {
            // A linear congruential generator; not for anything but test data.
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 33) as f64 / (1u64 << 30) as f64 - 1.0) * amplitude
        })
        .collect())
}
