//! Proving-ground harness for `spectral-est`: runs the README quick-start workload
//! 20 times, asserting its checks every iteration, and prints a deterministic
//! iteration count plus measured wall time. Same count on every machine;
//! elapsed time is the measured part. See docs/THOR-PROVING-GROUND.md.
#![allow(unused_variables, unused_mut)]

use spectral_est::{periodogram, sine_wave, welch_psd};

fn main() {
    let iterations: u64 = 20;
    let start = std::time::Instant::now();
    let mut count_checksum: u64 = 0;
    for i in 0..iterations {
        count_checksum += i + 1;
        let signal = sine_wave(50.0, 1024, 1000.0).unwrap();
        let psd = periodogram(&signal).unwrap();
        let welch = welch_psd(&signal, 256, 128).unwrap();
        assert_eq!(psd.len(), 513);
        assert_eq!(welch.len(), 129);
    }
    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
    println!(
        "proving_ground crate=spectral-est iterations={iterations} count_checksum={count_checksum} elapsed_ms={elapsed_ms:.3}"
    );
}
