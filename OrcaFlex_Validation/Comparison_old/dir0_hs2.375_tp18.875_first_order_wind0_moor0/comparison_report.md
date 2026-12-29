# OrcaFlex seed comparison with RAFT

Conditions analyzed: 1. Seed limit per condition: 6.

RAFT references are deterministic frequency-domain calculations. Wind/controller time histories and OrcaFlex random seeds are not reproduced.
Folder/file labels and the available root model export do not verify run-specific settings for every seed; inspect the manifest before interpreting differences.

## Conditions

| Condition | Spectrum labels | Hs [m] | Tp [s] | Heading [deg] | Gamma | Wind [m/s] | Seeds | Exports |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| JONSWAP_gamma1_Dir0_Hs2.375m_Tp18.875s_first_order_no_wind | JONSWAP | 2.375 | 18.875 | 0.0 | 1.0 | 0.0 | 1 | Nacelle, VolTurnUS |

## Metric interpretation

Regular cases use the OrcaFlex harmonic amplitude at 1/Tp and scale the RAFT selected component by the measured (or nominal H/2) wave amplitude. RAFT's single-frequency helper still runs a full JONSWAP spectrum; this is a linear component comparison, not a monochromatic RAFT simulation.

Only the platform export (VolTurnUS, or floater if that is the available platform export) is compared with RAFT platform DOFs. Turbine and nacelle exports are not compared against platform responses.
Irregular cases report OrcaFlex time-history statistics and Welch spectral variance alongside integrated RAFT displacement spectra. RAFT standard deviation is deterministic, not seed-specific, and excludes OrcaFlex stochastic effects.
RAFT mooring added-mass and drag coefficients are aligned to OrcaFlex. RAFT uses one mooring diameter while OrcaFlex distinguishes structural OD from hydrodynamic drag diameter; see the manifest for this limitation.

RAFT execution was performed.
OrcaFlex wave-load setup: First-order-only export folder supplied for this comparison; heading is user-confirmed Dir0; wind set to 0 m/s; RAFT moorMod 0 quasi-static; per-run OrcaFlex model settings are not embedded in CSV exports..
Per-seed metrics: 12 rows in `per_seed_metrics.csv`.
