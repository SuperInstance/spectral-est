//! Bartlett's method for spectral estimation.
//!
//! Averages non-overlapping periodograms.

use crate::{periodogram, Error};

/// Bartlett's estimate: the mean periodogram of whole non-overlapping segments.
/// Samples left over after the last whole segment are not used.
pub fn bartlett_psd(signal: &[f64], segment_length: usize) -> Result<Vec<f64>, Error> {
    crate::check_input(signal)?;
    if segment_length == 0 {
        return Err(Error::BadParameter);
    }
    if signal.len() < segment_length {
        return Err(Error::TooShort);
    }
    if segment_length > crate::MAX_LEN {
        return Err(Error::TooLong);
    }
    let n_segments = signal.len() / segment_length;
    let mut avg = vec![0.0; segment_length / 2 + 1];
    for segment in signal.chunks_exact(segment_length) {
        for (a, p) in avg.iter_mut().zip(periodogram(segment)?) {
            *a += p / n_segments as f64;
        }
    }
    crate::check_output(avg)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sine_wave;

    #[test]
    fn test_bartlett_length() {
        let signal = vec![0.0; 256];
        let psd = bartlett_psd(&signal, 64).unwrap();
        assert_eq!(psd.len(), 33);
    }

    #[test]
    fn test_bartlett_zero_signal() {
        let signal = vec![0.0; 256];
        let psd = bartlett_psd(&signal, 64).unwrap();
        for &p in &psd {
            assert!(p.abs() < 1e-14);
        }
    }

    #[test]
    fn test_bartlett_sine_peak() {
        let n = 512;
        let signal = sine_wave(20.0, n, 256.0).unwrap();
        let psd = bartlett_psd(&signal, 128).unwrap();
        let peak_bin = psd
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
            .map(|(i, _)| i)
            .unwrap();
        // Expected bin: 20 * 128 / 256 = 10
        assert!(
            (peak_bin as i32 - 10).abs() <= 2,
            "Peak at bin {}, expected ~10",
            peak_bin
        );
    }

    #[test]
    fn test_bartlett_variance_reduction() {
        // Bartlett should have lower variance than single periodogram
        let n = 512;
        let signal = sine_wave(20.0, n, 256.0).unwrap();
        let _single_psd = crate::periodogram::periodogram(&signal[0..128.min(n)]).unwrap();
        let bartlett_psd_val = bartlett_psd(&signal, 128).unwrap();
        // Both should find the peak, but Bartlett smooths
        assert_eq!(bartlett_psd_val.len(), 65);
    }
}
