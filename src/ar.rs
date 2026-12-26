//! Autoregressive (AR) spectral estimation using Yule-Walker method.
//!
//! The model is `x[t] = a[1] x[t-1] + ... + a[p] x[t-p] + e[t]`.

use crate::{Error, MAX_LEN};

/// Solve the Yule-Walker equations by Levinson-Durbin recursion.
///
/// Given autocorrelation `r[0..=p]`, returns `a[1..=p]` and the variance of `e`.
pub fn levinson_durbin(autocorr: &[f64]) -> Result<(Vec<f64>, f64), Error> {
    crate::check_input(autocorr)?;
    let p = autocorr.len() - 1;
    if p > MAX_LEN {
        return Err(Error::TooLong);
    }
    let mut a: Vec<f64> = Vec::with_capacity(p);
    let mut error = autocorr[0];
    if error <= 0.0 {
        return Err(Error::Degenerate);
    }
    for m in 1..=p {
        if error <= 0.0 {
            return Err(Error::Degenerate);
        }
        let predicted: f64 = (1..m).map(|k| a[k - 1] * autocorr[m - k]).sum();
        let reflection = (autocorr[m] - predicted) / error;
        if !reflection.is_finite() || reflection.abs() > 1.0 {
            return Err(Error::Degenerate);
        }
        let mut next: Vec<f64> = (1..m)
            .map(|k| a[k - 1] - reflection * a[m - 1 - k])
            .collect();
        next.push(reflection);
        a = next;
        error *= 1.0 - reflection * reflection;
    }
    Ok((a, error))
}

/// Estimate an AR model of the given order by the Yule-Walker method, from the
/// biased autocorrelation. The mean is not removed first: subtract it yourself.
pub fn yule_walker(signal: &[f64], order: usize) -> Result<(Vec<f64>, f64), Error> {
    levinson_durbin(&autocorrelation(signal, order)?)
}

/// Biased autocorrelation estimate at lags `0..=max_lag`.
/// `max_lag` must be below the signal length.
pub fn autocorrelation(signal: &[f64], max_lag: usize) -> Result<Vec<f64>, Error> {
    crate::check_input(signal)?;
    if max_lag > MAX_LEN {
        return Err(Error::TooLong);
    }
    let n = signal.len();
    if max_lag >= n {
        return Err(Error::TooShort);
    }
    crate::check_output(
        (0..=max_lag)
            .map(|lag| {
                let sum: f64 = signal.iter().zip(&signal[lag..]).map(|(a, b)| a * b).sum();
                sum / n as f64
            })
            .collect(),
    )
}

/// The model's density `error_var / |1 - sum a[k] e^(-ik w)|^2` at `n_points`
/// frequencies from 0 to pi inclusive.
///
/// This is the two-sided density. To compare with [`periodogram`](crate::periodogram),
/// double every value except those at 0 and pi.
pub fn ar_spectrum(ar_coeffs: &[f64], error_var: f64, n_points: usize) -> Result<Vec<f64>, Error> {
    if ar_coeffs.iter().any(|a| !a.is_finite()) || !error_var.is_finite() {
        return Err(Error::NotFinite);
    }
    if ar_coeffs.len() > MAX_LEN || n_points > MAX_LEN {
        return Err(Error::TooLong);
    }
    if error_var < 0.0 || n_points < 2 {
        return Err(Error::BadParameter);
    }
    crate::check_output(
        (0..n_points)
            .map(|i| {
                let omega = std::f64::consts::PI * i as f64 / (n_points - 1) as f64;
                let (mut re, mut im) = (1.0, 0.0);
                for (k, &a) in ar_coeffs.iter().enumerate() {
                    let angle = omega * (k + 1) as f64;
                    re -= a * angle.cos();
                    im += a * angle.sin();
                }
                error_var / (re * re + im * im)
            })
            .collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_autocorrelation_at_zero_lag() {
        let signal = [1.0, 2.0, 3.0, 4.0];
        let r = autocorrelation(&signal, 3).unwrap();
        // r[0] should be the average power
        let expected = (1.0 + 4.0 + 9.0 + 16.0) / 4.0;
        assert!((r[0] - expected).abs() < 1e-14);
    }

    #[test]
    fn test_autocorrelation_length() {
        let signal = [1.0, 2.0, 3.0];
        let r = autocorrelation(&signal, 2).unwrap(); // max_lag capped at n-1=2
        assert_eq!(r.len(), 3);
    }

    #[test]
    fn test_levinson_durbin_order_1() {
        let r = [1.0, 0.5];
        let (a, err) = levinson_durbin(&r).unwrap();
        assert_eq!(a.len(), 1);
        // Levinson returns a[0] = reflection = 0.5
        assert!((a[0] - 0.5).abs() < 1e-14, "a[0]={}", a[0]);
        assert!((err - 0.75).abs() < 1e-14, "err={}", err);
    }

    #[test]
    fn test_yule_walker_white_noise() {
        // Use actual-like noise
        let signal = [
            0.3, -0.7, 0.5, -0.2, 0.8, -0.4, 0.1, -0.6, 0.9, -0.3, 0.4, -0.8, 0.6, -0.1, 0.2, -0.5,
        ];
        let (coeffs, err) = yule_walker(&signal, 2).unwrap();
        assert_eq!(coeffs.len(), 2);
        assert!(err > 0.0, "Error variance should be positive");
    }

    #[test]
    fn test_yule_walker_order() {
        let signal = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let (coeffs, _) = yule_walker(&signal, 3).unwrap();
        assert_eq!(coeffs.len(), 3);
    }

    #[test]
    fn test_ar_spectrum_length() {
        let coeffs = vec![0.5, -0.3];
        let spectrum = ar_spectrum(&coeffs, 1.0, 128).unwrap();
        assert_eq!(spectrum.len(), 128);
    }

    #[test]
    fn test_ar_spectrum_positive() {
        let coeffs = vec![0.5, -0.3];
        let spectrum = ar_spectrum(&coeffs, 1.0, 64).unwrap();
        for &s in &spectrum {
            assert!(s > 0.0, "AR spectrum should be positive");
        }
    }

    #[test]
    fn test_levinson_durbin_stability() {
        // Reflection coefficients should be < 1 for stable AR process
        let r = [1.0, 0.8, 0.5, 0.3, 0.1];
        let (_, err) = levinson_durbin(&r).unwrap();
        assert!(
            err > 0.0,
            "Prediction error should be positive for stable process"
        );
    }
}
