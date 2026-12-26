# spectral-est

Power spectral density estimation in pure Rust.

## Features

- **Periodogram** — Classic non-parametric spectral estimation
- **Welch's method** — Averaged overlapping windowed periodograms
- **Bartlett's method** — Averaged non-overlapping periodograms
- **AR (Yule-Walker)** — Autoregressive parametric spectral estimation
- **Window functions** — Hann, Hamming, Bartlett windows

## Modules

| Module | Description |
|--------|-------------|
| `periodogram` | Periodogram spectral estimation |
| `welch` | Welch's method |
| `ar` | Autoregressive / Yule-Walker |
| `bartlett` | Bartlett's method |
| `window` | Window functions |

## Quick Start

```rust
use spectral_est::{periodogram, welch_psd, sine_wave};

let signal = sine_wave(50.0, 1024, 1000.0).unwrap();
let psd = periodogram(&signal).unwrap();
let welch = welch_psd(&signal, 256, 128).unwrap();
assert_eq!(psd.len(), 513);
assert_eq!(welch.len(), 129);
```

Densities are for a sample rate of 1: divide by your sample rate. The
periodogram, Welch and Bartlett results are one-sided; `ar_spectrum` is
two-sided. No mean is removed. The transform is a direct DFT, at most 65536
points long.

## License

MIT
