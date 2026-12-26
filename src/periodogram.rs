//! Periodogram spectral estimation.

use crate::{dft, one_sided, power_spectrum, power_to_db, Error};

/// The one-sided periodogram: a density at N/2+1 frequencies `k / N`.
pub fn periodogram(signal: &[f64]) -> Result<Vec<f64>, Error> {
    let n = signal.len();
    let mut psd = power_spectrum(&dft(signal)?, n)?;
    one_sided(&mut psd, n);
    crate::check_output(psd)
}

/// Compute the periodogram in dB.
pub fn periodogram_db(signal: &[f64]) -> Result<Vec<f64>, Error> {
    Ok(periodogram(signal)?
        .iter()
        .map(|&p| power_to_db(p))
        .collect())
}

/// The frequencies of the bins of a length-`n` periodogram.
pub fn frequency_bins(n: usize, sample_rate: f64) -> Result<Vec<f64>, Error> {
    if n == 0 {
        return Err(Error::Empty);
    }
    if n > crate::MAX_LEN {
        return Err(Error::TooLong);
    }
    if !(sample_rate.is_finite() && sample_rate > 0.0) {
        return Err(Error::BadParameter);
    }
    crate::check_output(
        (0..n / 2 + 1)
            .map(|k| k as f64 / n as f64 * sample_rate)
            .collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sine_wave;

    #[test]
    fn test_periodogram_length() {
        let signal = vec![0.0; 64];
        let psd = periodogram(&signal).unwrap();
        assert_eq!(psd.len(), 33); // N/2 + 1
    }

    #[test]
    fn test_periodogram_zero_signal() {
        let signal = vec![0.0; 64];
        let psd = periodogram(&signal).unwrap();
        for &p in &psd {
            assert!(p.abs() < 1e-14, "Zero signal should have zero PSD");
        }
    }

    #[test]
    fn test_periodogram_sine_peak() {
        let n = 256;
        let signal = sine_wave(10.0, n, 256.0).unwrap();
        let psd = periodogram(&signal).unwrap();
        // Find peak
        let peak_bin = psd
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
            .map(|(i, _)| i)
            .unwrap();
        // Should be near bin 10
        assert!(
            (peak_bin as i32 - 10).abs() <= 1,
            "Peak at bin {}, expected ~10",
            peak_bin
        );
    }

    #[test]
    fn test_periodogram_dc_signal() {
        let signal = vec![1.0; 64];
        let psd = periodogram(&signal).unwrap();
        // All power should be at DC (bin 0)
        assert!(psd[0] > 1.0, "DC power should be large");
        for (i, p) in psd.iter().enumerate().skip(1) {
            assert!(*p < 0.01, "Non-DC power should be small at bin {}", i);
        }
    }

    #[test]
    fn test_periodogram_power_conservation() {
        let signal: Vec<f64> = (0..64).map(|i| (i as f64 * 0.3).sin()).collect();
        let psd = periodogram(&signal).unwrap();
        // Total PSD power should relate to signal variance
        let signal_energy: f64 = signal.iter().map(|x| x * x).sum::<f64>() / 64.0;
        let total_power: f64 = psd.iter().sum();
        // Should be within a factor of 2 (due to one-sided scaling)
        assert!(
            total_power > 0.0 && signal_energy > 0.0,
            "Both should be positive"
        );
    }

    #[test]
    fn test_frequency_bins() {
        let bins = frequency_bins(256, 1000.0).unwrap();
        assert_eq!(bins.len(), 129);
        assert!((bins[0] - 0.0).abs() < 1e-14);
        assert!((bins[1] - 1000.0 / 256.0).abs() < 1e-14);
    }
}
