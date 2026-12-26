//! Welch's method for power spectral density estimation.
//!
//! Averages modified periodograms from overlapping segments.

use crate::window::generate_hann;
use crate::{dft, one_sided, power_spectrum, Error, MAX_LEN};

/// Welch's estimate with a symmetric Hann window, one-sided, divided by the
/// window's energy. Samples left over after the last whole segment are not used.
///
/// Errors if the signal is shorter than one segment, or if the window has no
/// energy (`segment_length == 2`).
pub fn welch_psd(signal: &[f64], segment_length: usize, overlap: usize) -> Result<Vec<f64>, Error> {
    crate::check_input(signal)?;
    if segment_length == 0 || overlap >= segment_length {
        return Err(Error::BadParameter);
    }
    if segment_length > MAX_LEN {
        return Err(Error::TooLong);
    }
    if signal.len() < segment_length {
        return Err(Error::TooShort);
    }
    let window = generate_hann(segment_length)?;
    let energy: f64 = window.iter().map(|w| w * w).sum();
    if energy < 1e-12 {
        return Err(Error::BadParameter);
    }
    let hop = segment_length - overlap;
    let n_segments = (signal.len() - segment_length) / hop + 1;
    let mut avg = vec![0.0; segment_length / 2 + 1];
    for seg in 0..n_segments {
        let segment = &signal[seg * hop..seg * hop + segment_length];
        let windowed: Vec<f64> = segment.iter().zip(&window).map(|(x, w)| x * w).collect();
        // |X|^2 / energy
        let psd = power_spectrum(&dft(&windowed)?, segment_length)?;
        for (a, p) in avg.iter_mut().zip(psd) {
            *a += p * (segment_length as f64 / energy) / n_segments as f64;
        }
    }
    one_sided(&mut avg, segment_length);
    crate::check_output(avg)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sine_wave;

    #[test]
    fn test_welch_length() {
        let signal = vec![0.0; 256];
        let psd = welch_psd(&signal, 64, 32).unwrap();
        assert_eq!(psd.len(), 33); // 64/2 + 1
    }

    #[test]
    fn test_welch_zero_signal() {
        let signal = vec![0.0; 256];
        let psd = welch_psd(&signal, 64, 32).unwrap();
        for &p in &psd {
            assert!(p.abs() < 1e-14);
        }
    }

    #[test]
    fn test_welch_sine_peak() {
        let n = 1024;
        let signal = sine_wave(50.0, n, 1000.0).unwrap();
        let psd = welch_psd(&signal, 256, 128).unwrap();
        // Find peak
        let peak_bin = psd
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
            .map(|(i, _)| i)
            .unwrap();
        // Expected bin: 50 * 256 / 1000 = 12.8
        let expected_bin = (50.0_f64 * 256.0 / 1000.0).round() as usize;
        assert!(
            (peak_bin as i32 - expected_bin as i32).abs() <= 2,
            "Peak at bin {}, expected ~{}",
            peak_bin,
            expected_bin
        );
    }

    #[test]
    fn test_welch_no_overlap() {
        let signal = sine_wave(10.0, 256, 256.0).unwrap();
        let psd = welch_psd(&signal, 64, 0).unwrap();
        assert_eq!(psd.len(), 33);
    }

    #[test]
    fn test_welch_full_overlap() {
        let signal = sine_wave(10.0, 128, 256.0).unwrap();
        let psd = welch_psd(&signal, 64, 63).unwrap();
        assert_eq!(psd.len(), 33);
    }
}
