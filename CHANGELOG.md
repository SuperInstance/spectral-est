# Changelog

## 0.2.0

Functions now return `Result`: empty, non-finite, too short or impossible input
is an error.

- Welch divides by the window's energy, not the windowed signal's, so the
  estimate follows the signal's amplitude.
- `ar_spectrum` uses the sign that matches `yule_walker`: a low-pass model now
  peaks at zero.
- The highest bin of an odd-length periodogram or Bartlett estimate is doubled.
- The Bartlett window no longer goes above 1 for even lengths.
- `white_noise` is centred on zero.
- Length-1 windows are `[1.0]` instead of NaN.
- `yule_walker` refuses an order not below the signal length.
- Licence: MIT.
