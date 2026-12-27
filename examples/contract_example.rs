// Compile-verified copy of the CONTRACT.md example.
fn main() {
    use spectral_est::{periodogram, sine_wave, welch_psd};
    let signal = sine_wave(50.0, 1024, 1000.0).unwrap();
    assert_eq!(periodogram(&signal).unwrap().len(), 513);
    assert_eq!(welch_psd(&signal, 256, 128).unwrap().len(), 129);
}
