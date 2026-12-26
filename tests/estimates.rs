//! Reference values from scipy (periodogram, welch, solve_toeplitz, freqz),
//! `fs = 1`, `detrend=False`.
#![allow(clippy::excessive_precision)] // printed by scipy

use spectral_est::ar::{ar_spectrum, autocorrelation, levinson_durbin, yule_walker};
use spectral_est::window::*;
use spectral_est::*;

const P9: [f64; 5] = [
    1.562500000000000e-02,
    1.439913432941611e+00,
    1.922326750925641e+00,
    8.437500000000000e-01,
    4.815098161327467e-01,
];
const P8: [f64; 5] = [
    4.882812499999995e-02,
    9.229099033738500e-01,
    1.550781250000000e+00,
    2.116152596626150e+00,
    1.953125000000002e-03,
];
const W: [f64; 5] = [
    1.153173140386077e+00,
    1.396751619787151e+00,
    8.636027561254582e-01,
    8.579411112206844e-01,
    5.099292158197518e-01,
];
const WE: [f64; 5] = [
    1.321848991438853e+00,
    1.685643533085863e+00,
    7.308767756801342e-01,
    6.908736109045898e-01,
    3.083193903479111e-01,
];
const B: [f64; 4] = [
    1.382254464285714e+00,
    1.140470321529629e+00,
    3.407632918402996e-01,
    1.320105672344357e+00,
];
const A: [f64; 3] = [
    2.912403866985681e-01,
    1.495834529148207e-01,
    1.744464935687970e-01,
];
const E: f64 = 4.789514490107628e-01;
const S: [f64; 5] = [
    3.235788585789855e+00,
    4.472131690753458e-01,
    3.587159772042687e-01,
    3.977055754855496e-01,
    2.765103878013739e-01,
];

fn sig(n: usize) -> Vec<f64> {
    (0..n)
        .map(|i| (((i * i * 7 + i * 3 + 1) % 23) as f64 - 11.0) / 8.0)
        .collect()
}

fn close(got: &[f64], want: &[f64]) {
    assert_eq!(got.len(), want.len(), "{got:?}");
    for (g, w) in got.iter().zip(want) {
        assert!((g - w).abs() <= 1e-9 * w.abs().max(1.0), "{got:?} {want:?}");
    }
}

#[test]
fn periodogram_matches_scipy_for_odd_and_even_length() {
    close(&periodogram(&sig(9)).unwrap(), &P9);
    close(&periodogram(&sig(8)).unwrap(), &P8);
}

#[test]
fn periodogram_keeps_the_power_of_random_signals() {
    for n in 1..80 {
        let x = white_noise(n, 3.0, n as u64).unwrap();
        let power = x.iter().map(|v| v * v).sum::<f64>() / n as f64;
        let total = periodogram(&x).unwrap().iter().sum::<f64>() / n as f64;
        assert!((total - power).abs() < 1e-9, "n = {n}: {total} {power}");
    }
}

#[test]
fn welch_and_bartlett_match_scipy() {
    close(&welch_psd(&sig(40), 9, 4).unwrap(), &W);
    close(&welch_psd(&sig(40), 8, 6).unwrap(), &WE);
    close(&bartlett_psd(&sig(30), 7).unwrap(), &B);
}

#[test]
fn welch_scales_with_the_square_of_the_amplitude() {
    let x = sig(64);
    let loud: Vec<f64> = x.iter().map(|v| v * 100.0).collect();
    let a = welch_psd(&x, 16, 8).unwrap();
    for (a, b) in a.iter().zip(welch_psd(&loud, 16, 8).unwrap()) {
        assert!((b - a * 1e4).abs() <= 1e-9 * b.abs().max(1.0));
    }
}

#[test]
fn yule_walker_and_its_spectrum_match_scipy() {
    let (a, e) = yule_walker(&sig(50), 3).unwrap();
    close(&a, &A);
    close(&[e], &[E]);
    close(&ar_spectrum(&a, e, 5).unwrap(), &S);
}

#[test]
fn a_low_pass_model_peaks_at_zero() {
    let s = ar_spectrum(&[0.9], 1.0, 3).unwrap();
    close(&s, &[100.0, 1.0 / 1.81, 1.0 / 3.61]);
}

#[test]
fn windows() {
    close(
        &generate_bartlett(4).unwrap(),
        &[0.0, 2.0 / 3.0, 2.0 / 3.0, 0.0],
    );
    close(&generate_bartlett(5).unwrap(), &[0.0, 0.5, 1.0, 0.5, 0.0]);
    close(&generate_hann(1).unwrap(), &[1.0]);
    close(&hann_window(&[2.0]).unwrap(), &[2.0]);
    assert_eq!(coherent_gain(&[]), Err(Error::Empty));
}

#[test]
fn noise_is_centred() {
    let x = white_noise(20000, 1.0, 7).unwrap();
    assert!(x.iter().all(|v| (-1.0..1.0).contains(v)));
    assert!((x.iter().sum::<f64>() / 20000.0).abs() < 0.02);
}

#[test]
fn bad_input_is_an_error() {
    assert_eq!(periodogram(&[]), Err(Error::Empty));
    assert_eq!(periodogram(&[1.0, f64::NAN]), Err(Error::NotFinite));
    assert_eq!(periodogram(&[1e200; 4]), Err(Error::Overflow));
    assert_eq!(periodogram(&vec![0.0; MAX_LEN + 1]), Err(Error::TooLong));
    assert_eq!(welch_psd(&[1.0; 4], 8, 0), Err(Error::TooShort));
    assert_eq!(welch_psd(&[1.0; 4], 2, 0), Err(Error::BadParameter));
    assert_eq!(welch_psd(&[1.0; 4], 4, 4), Err(Error::BadParameter));
    assert_eq!(bartlett_psd(&[1.0; 4], 8), Err(Error::TooShort));
    assert_eq!(bartlett_psd(&[1.0; 4], 0), Err(Error::BadParameter));
    assert_eq!(yule_walker(&[], 1), Err(Error::Empty));
    assert_eq!(yule_walker(&[0.0; 8], 2), Err(Error::Degenerate));
    assert_eq!(yule_walker(&[1.0; 3], 3), Err(Error::TooShort));
    assert_eq!(autocorrelation(&[1.0], usize::MAX), Err(Error::TooLong));
    assert_eq!(levinson_durbin(&[1.0, 2.0]), Err(Error::Degenerate));
    assert_eq!(ar_spectrum(&[1.0], 1.0, 4), Err(Error::Overflow));
    assert_eq!(ar_spectrum(&[0.5], 1.0, 1), Err(Error::BadParameter));
    assert_eq!(sine_wave(1.0, 4, 0.0), Err(Error::BadParameter));
    assert_eq!(white_noise(usize::MAX, 1.0, 0), Err(Error::TooLong));
    assert!(power_to_db(f64::NAN).is_nan());
}
