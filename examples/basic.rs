//! Basic example for `spectral-est`, from the README quick-start (verified as a doctest where the crate includes it).
#![allow(unused_variables, unused_mut)]

use spectral_est::{periodogram, sine_wave, welch_psd};

fn main() {
    let signal = sine_wave(50.0, 1024, 1000.0).unwrap();
    let psd = periodogram(&signal).unwrap();
    let welch = welch_psd(&signal, 256, 128).unwrap();
    assert_eq!(psd.len(), 513);
    assert_eq!(welch.len(), 129);
    println!("spectral-est basic example ok");
}
