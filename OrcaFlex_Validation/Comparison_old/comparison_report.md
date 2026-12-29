# Regular-wave OrcaFlex / RAFT comparison

Frequency: 0.062500 Hz (16.0 s).
RAFT selected component amplitude: 0.603147 m.
OrcaFlex measured wave amplitude from Sea surface Z: 0.269674 m.
Summary uses the trailing 10-cycle window; see `window_sensitivity.csv` before interpreting stability.

## Interpretation limits

- Plot compares RAFT with OrcaFlex Primary WF only. Frame, origin, and filtering are unverified.
- First-order-style wave-frequency comparison, not strictly first-order-only: OrcaFlex second-order drift loads are enabled.
- Metric: fitted 16 s harmonic RMS = sinusoid amplitude / sqrt(2); not total time-history RMS. Means are separate.
- This is a single-frequency comparison, not a comparison of full JONSWAP and regular-wave statistics.
- Several motion fits have residual RMS larger than their 16 s harmonic amplitude; those harmonic estimates are not clean single-frequency responses. Check `window_sensitivity.csv` and the time-history plot before drawing quantitative conclusions.
