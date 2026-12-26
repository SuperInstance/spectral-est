//! Window functions for spectral estimation.
//!
//! The windows are symmetric. A window of length 1 is `[1.0]`.

use crate::{Error, MAX_LEN};

fn generate(n: usize, w: impl Fn(f64) -> f64) -> Result<Vec<f64>, Error> {
    if n == 0 {
        return Err(Error::Empty);
    }
    if n > MAX_LEN {
        return Err(Error::TooLong);
    }
    if n == 1 {
        return Ok(vec![1.0]);
    }
    Ok((0..n).map(|i| w(i as f64 / (n - 1) as f64)).collect())
}

fn apply(signal: &[f64], window: Vec<f64>) -> Result<Vec<f64>, Error> {
    crate::check_input(signal)?;
    Ok(signal.iter().zip(window).map(|(x, w)| x * w).collect())
}

/// Generate a Hann window of given length.
pub fn generate_hann(n: usize) -> Result<Vec<f64>, Error> {
    generate(n, |p| 0.5 * (1.0 - (2.0 * std::f64::consts::PI * p).cos()))
}

/// Generate a Hamming window of given length.
pub fn generate_hamming(n: usize) -> Result<Vec<f64>, Error> {
    generate(n, |p| 0.54 - 0.46 * (2.0 * std::f64::consts::PI * p).cos())
}

/// Generate a Bartlett (triangular) window of given length.
pub fn generate_bartlett(n: usize) -> Result<Vec<f64>, Error> {
    generate(n, |p| 1.0 - (2.0 * p - 1.0).abs())
}

/// Apply a Hann window to a signal.
pub fn hann_window(signal: &[f64]) -> Result<Vec<f64>, Error> {
    apply(signal, generate_hann(signal.len())?)
}

/// Apply a Hamming window to a signal.
pub fn hamming_window(signal: &[f64]) -> Result<Vec<f64>, Error> {
    apply(signal, generate_hamming(signal.len())?)
}

/// Apply a Bartlett (triangular) window to a signal.
pub fn bartlett_window(signal: &[f64]) -> Result<Vec<f64>, Error> {
    apply(signal, generate_bartlett(signal.len())?)
}

/// Compute the coherent gain of a window (average of window values).
pub fn coherent_gain(window: &[f64]) -> Result<f64, Error> {
    crate::check_input(window)?;
    let mean = window.iter().map(|w| w / window.len() as f64).sum::<f64>();
    Ok(mean)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_hann_endpoints() {
        let w = generate_hann(101).unwrap();
        assert!(w[0].abs() < 1e-14);
        assert!(w[100].abs() < 1e-14);
    }

    #[test]
    fn test_hann_peak() {
        let w = generate_hann(101).unwrap();
        assert!((w[50] - 1.0).abs() < 1e-14);
    }

    #[test]
    fn test_hamming_symmetry() {
        let w = generate_hamming(51).unwrap();
        for i in 0..25 {
            assert!((w[i] - w[50 - i]).abs() < 1e-14);
        }
    }

    #[test]
    fn test_bartlett_peak() {
        let w: Vec<f64> = (0..51)
            .map(|i| {
                if i <= 25 {
                    2.0 * i as f64 / 50.0
                } else {
                    2.0 - 2.0 * i as f64 / 50.0
                }
            })
            .collect();
        assert!((w[25] - 1.0).abs() < 1e-14);
        assert!((w[0]).abs() < 1e-14);
    }

    #[test]
    fn test_coherent_gain_hann() {
        let w = generate_hann(1001).unwrap();
        let gain = coherent_gain(&w).unwrap();
        assert!(
            (gain - 0.5).abs() < 0.01,
            "Hann coherent gain should be ~0.5, got {}",
            gain
        );
    }
}
