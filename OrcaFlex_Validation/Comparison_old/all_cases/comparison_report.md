# OrcaFlex seed comparison with RAFT

Conditions analyzed: 6. Seed limit per condition: 6.

RAFT references are deterministic frequency-domain calculations. Wind/controller time histories and OrcaFlex random seeds are not reproduced.
Folder/file labels and the available root model export do not verify run-specific settings for every seed; inspect the manifest before interpreting differences.

## Conditions

| Condition | Spectrum labels | Hs [m] | Tp [s] | Heading [deg] | Gamma | Wind [m/s] | Seeds | Exports |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| JONSWAP_gamma1_Dir0_Hs1.875m_Tp21.125s_wind | JONSWAP | 1.875 | 21.125 | 0.0 | 1.0 | 17.1 | 6 | IEA15MW, VolTurnUS |
| JONSWAP_gamma1_Dir0_Hs2.375m_Tp18.875s_wind | JONSWAP | 2.375 | 18.875 | 0.0 | 1.0 | 17.1 | 6 | IEA15MW, VolTurnUS |
| JONSWAP_gamma1_Dir30_Hs2.375m_Tp18.875s_wind | JONSWAP | 2.375 | 18.875 | 30.0 | 1.0 | 17.1 | 3 | IEA15MW, VolTurnUS |
| Regular_Dir0_Hs0.5395_Tp16_no_wind | regular | 0.5395 | 16.0 | 0.0 | 3.3 | 0.0 | 1 | IEA15MW, floater |
| Regular_Dir0_Hs0.5395_Tp16_wind | regular | 0.5395 | 16.0 | 0.0 | 3.3 | 17.1 | 6 | IEA15MW, floater |
| Regular_Dir0_Hs2.125_Tp6.375_wind | regular, PM | 2.125 | 6.375 | 0.0 | 1.0 | 17.1 | 1 | IEA15MW, floater |

## Metric interpretation

Regular cases use the OrcaFlex harmonic amplitude at 1/Tp and scale the RAFT selected component by the measured (or nominal H/2) wave amplitude. RAFT's single-frequency helper still runs a full JONSWAP spectrum; this is a linear component comparison, not a monochromatic RAFT simulation.

Irregular cases report OrcaFlex time-history statistics and Welch spectral variance alongside integrated RAFT displacement spectra. RAFT standard deviation is not seed-specific and excludes OrcaFlex stochastic wind/controller effects.

RAFT execution was performed.
Per-seed metrics: 414 rows in `per_seed_metrics.csv`.
