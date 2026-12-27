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

## Installation

```toml
[dependencies]
spectral-est = "0.2"
```

## Limitations

This is a 0.x research-grade crate: the API may change between minor versions, and it has not been independently audited. Where results are numerical, they are computed in floating point with tolerances, so validate against your own references before relying on them in production.

## Links

- API docs: https://docs.rs/spectral-est
- crates.io: https://crates.io/crates/spectral-est
- Sibling crate: [spectral-prosody](https://crates.io/crates/spectral-prosody)
- Sibling crate: [spectral-fleet](https://crates.io/crates/spectral-fleet)
- Sibling crate: [spectral-graph-v2](https://crates.io/crates/spectral-graph-v2)
- Sibling crate: [spectral-conservation](https://crates.io/crates/spectral-conservation)

## License

MIT
