# OrcaFlex / RAFT Results Summary

> **Preliminary:** these tables and plots use the initial RAFT frequency grid. The irregular spectral estimates omit frequencies above 0.15 Hz; the 6.375 s case peak is outside that grid. Recalculate before quantitative conclusions.

The RAFT model is parked and does not reproduce OrcaFlex controller/aerodynamic wind histories. Frames, origins, and run-specific settings remain unverified.

## Irregular Conditions

Primary platform candidate: VolTurnUS / Primary WF. Irregular-wave amplitude level is defined here as 2 sigma (half of the conventional response Hs=4 sigma). It is an equivalent statistical amplitude, not a single-frequency crest amplitude.

| Condition | DOF | Seeds | OrcaFlex amplitude level, 2 sigma +/- seed SD | RAFT amplitude level, 2 sigma* |
|---|---|---:|---:|---:|
| Hs 1.875, Tp 21.125, Dir 0 | surge (m) | 6 | 0.9135 +/- 4e-12 | 0.8816 |
| Hs 1.875, Tp 21.125, Dir 0 | sway (m) | 6 | 0.01169 +/- 1.5e-11 | 8.691e-13 |
| Hs 1.875, Tp 21.125, Dir 0 | heave (m) | 6 | 0.9948 +/- 4.6e-13 | 1.208 |
| Hs 1.875, Tp 21.125, Dir 0 | roll (deg) | 6 | 0.09034 +/- 3.7e-10 | 6.723e-12 |
| Hs 1.875, Tp 21.125, Dir 0 | pitch (deg) | 6 | 0.726 +/- 2.4e-11 | 2.451 |
| Hs 1.875, Tp 21.125, Dir 0 | yaw (deg) | 6 | 0.03105 +/- 4.7e-11 | 6.382e-14 |
| Hs 2.375, Tp 18.875, Dir 0 | surge (m) | 6 | 0.9926 +/- 1.5e-09 | 0.9903 |
| Hs 2.375, Tp 18.875, Dir 0 | sway (m) | 6 | 0.008631 +/- 9.7e-11 | 5.599e-13 |
| Hs 2.375, Tp 18.875, Dir 0 | heave (m) | 6 | 1.237 +/- 7.1e-09 | 1.47 |
| Hs 2.375, Tp 18.875, Dir 0 | roll (deg) | 6 | 0.02253 +/- 2.1e-10 | 4.318e-12 |
| Hs 2.375, Tp 18.875, Dir 0 | pitch (deg) | 6 | 0.4531 +/- 5.9e-10 | 1.834 |
| Hs 2.375, Tp 18.875, Dir 0 | yaw (deg) | 6 | 0.02924 +/- 7.9e-11 | 4.75e-14 |
| Hs 2.375, Tp 18.875, Dir 30 | surge (m) | 3 | 0.857 +/- 1.1e-11 | 0.856 |
| Hs 2.375, Tp 18.875, Dir 30 | sway (m) | 3 | 0.4768 +/- 3.7e-12 | 0.5038 |
| Hs 2.375, Tp 18.875, Dir 30 | heave (m) | 3 | 1.238 +/- 4.7e-13 | 1.483 |
| Hs 2.375, Tp 18.875, Dir 30 | roll (deg) | 3 | 0.4223 +/- 9.7e-11 | 1.005 |
| Hs 2.375, Tp 18.875, Dir 30 | pitch (deg) | 3 | 0.3681 +/- 1.1e-11 | 1.572 |
| Hs 2.375, Tp 18.875, Dir 30 | yaw (deg) | 3 | 0.1473 +/- 5.2e-12 | 0.1816 |

*RAFT reference uses the old 0.15 Hz cutoff and is preliminary.

## PM-Labeled Singleton

The folder label says `Regular`, while the export filenames say `PM`. These results are retained separately; the RAFT peak lies above the old 0.15 Hz cutoff and its spectral reference is invalid until recalculated.

| Export | DOF | Seeds | OrcaFlex amplitude level, 2 sigma | RAFT amplitude level (invalid) |
|---|---|---:|---:|---:|
| Floater | surge (m) | 1 | 2.718 | 0.266 |
| Floater | sway (m) | 1 | 0.04707 | 2.026e-15 |
| Floater | heave (m) | 1 | 0.1334 | 0.1332 |
| Floater | roll (deg) | 1 | 0.1181 | 1.726e-15 |
| Floater | pitch (deg) | 1 | 0.7237 | 0.1225 |
| Floater | yaw (deg) | 1 | 0.1192 | 1.482e-14 |

## Regular 16 s Condition

| Run | DOF | Seeds | OrcaFlex harmonic amplitude mean +/- seed SD | RAFT scaled component* |
|---|---|---:|---:|---:|
| No wind | surge (m) | 1 | 0.1986 +/- 0 | 0.214 |
| No wind | sway (m) | 1 | 5.144e-05 +/- 0 | 3.803e-15 |
| No wind | heave (m) | 1 | 0.1525 +/- 0 | 0.2595 |
| No wind | roll (deg) | 1 | 1.571e-05 +/- 0 | 5.347e-15 |
| No wind | pitch (deg) | 1 | 0.02705 +/- 0 | 0.05294 |
| No wind | yaw (deg) | 1 | 3.041e-05 +/- 0 | 1.823e-15 |
| 17.1 m/s input | surge (m) | 6 | 0.2086 +/- 2.8e-11 | 0.2139 |
| 17.1 m/s input | sway (m) | 6 | 0.0008665 +/- 1.4e-12 | 3.802e-15 |
| 17.1 m/s input | heave (m) | 6 | 0.1525 +/- 1.3e-11 | 0.2595 |
| 17.1 m/s input | roll (deg) | 6 | 0.002261 +/- 1.7e-11 | 5.345e-15 |
| 17.1 m/s input | pitch (deg) | 6 | 0.0213 +/- 8.3e-12 | 0.05293 |
| 17.1 m/s input | yaw (deg) | 6 | 0.001396 +/- 2e-12 | 1.823e-15 |

*RAFT value is scaled from a selected JONSWAP component and is not a pure regular-wave run.

## Figures

- `irregular_comparison.png`: irregular equivalent amplitude levels (2 sigma); RAFT remains preliminary.
- `pm_singleton_comparison.png`: PM-labeled singleton amplitude levels; RAFT old-grid value is invalid.
- `regular_16s_comparison.png`: 16 s floater harmonic amplitudes versus preliminary RAFT component scaling.
- `summary_all_families.csv`: grouped summaries for all available export families and channel sets.
