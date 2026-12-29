# Preliminary OrcaFlex / RAFT response comparison

Compared 1 conditions, 3 case/export combinations, and 186 seed/channel levels.

Irregular cases compare Welch spectral standard deviation integrated over the common RAFT/OrcaFlex frequency band. Regular cases compare fitted harmonic amplitudes at 1/Tp against a RAFT JONSWAP component scaled by measured wave amplitude (or nominal H/2 when unavailable). Error bars are the sample standard deviation across seeds; single-seed error bars are zero, not uncertainty estimates.

Motion uses Dynamic and Primary WF channels separately. Translation velocity and acceleration are global components; angular rates and accelerations are body-axis components converted from radians to degrees. RAFT is a linear platform-reference response; no point transformation is applied. Export reference points, axes and filtering must be verified before interpreting differences. Turbine and floater exports are shown separately and are not assumed equivalent.

RAFT uses a parked turbine and an assumed 17.1 m/s wind input except no-wind filenames. OrcaFlex run-specific wind, controller, wave settings, heading conventions, and transient treatment are not verified. The RAFT and OrcaFlex models are not matched sufficiently to establish validation.

Existing RAFT spectra are frequency-limited. Acceleration is especially sensitive to the missing high-frequency response, so band-limited levels are not total acceleration. The frequency cutoff has not been convergence-tested. Percentage differences are omitted when the RAFT value is at most 1e-8 in the displayed units.

| Condition | RAFT max frequency [Hz] | Wave peak [Hz] | Peak in band | Conflicting spectrum labels |
|---|---:|---:|---|---|
| JONSWAP_gamma1_Dir30_Hs2.375m_Tp18.875s_no_wind | 0.1590 | 0.0530 | yes | no |

A wave peak outside the RAFT band means the comparison excludes the peak; conflicting spectrum labels require checking the original simulation setup.

## Representative Platform Levels

Dynamic displacement and direct global translational/body angular acceleration, using the VolTurnUS export where available and floater otherwise. Differences are OrcaFlex minus RAFT, relative to RAFT. All values are preliminary.

| Condition | Export | Quantity | DOF | Unit | OrcaFlex mean | RAFT | Difference [%] |
|---|---|---|---|---|---:|---:|---:|
| JONSWAP_gamma1_Dir30_Hs2.375m_Tp18.875s_no_wind | VolTurnUS | displacement | surge | m | 0.4801 | 0.4275 | 12.3 |
| JONSWAP_gamma1_Dir30_Hs2.375m_Tp18.875s_no_wind | VolTurnUS | displacement | heave | m | 0.6125 | 0.74 | -17.2 |
| JONSWAP_gamma1_Dir30_Hs2.375m_Tp18.875s_no_wind | VolTurnUS | displacement | pitch | deg | 0.2161 | 0.7989 | -72.9 |
| JONSWAP_gamma1_Dir30_Hs2.375m_Tp18.875s_no_wind | VolTurnUS | acceleration | surge | m/s^2 | 0.04901 | 0.05906 | -17.0 |
| JONSWAP_gamma1_Dir30_Hs2.375m_Tp18.875s_no_wind | VolTurnUS | acceleration | heave | m/s^2 | 0.06783 | 0.1013 | -33.1 |
| JONSWAP_gamma1_Dir30_Hs2.375m_Tp18.875s_no_wind | VolTurnUS | acceleration | pitch | deg/s^2 | 0.02429 | 0.05309 | -54.3 |

## Repeated Histories

The following seed-labeled files have effectively identical Dynamic x time histories (absolute and relative tolerances 1e-8). This does not establish that other channels are identical, but the seeds must not be assumed independent without checking the source simulations.

- JONSWAP_gamma1_Dir30_Hs2.375m_Tp18.875s_no_wind / IEA15MW: seed 2 matches seed 1 in Dynamic x
- JONSWAP_gamma1_Dir30_Hs2.375m_Tp18.875s_no_wind / VolTurnUS: seed 2 matches seed 1 in Dynamic x
- JONSWAP_gamma1_Dir30_Hs2.375m_Tp18.875s_no_wind / IEA15MW: seed 3 matches seed 1 in Dynamic x
- JONSWAP_gamma1_Dir30_Hs2.375m_Tp18.875s_no_wind / VolTurnUS: seed 3 matches seed 1 in Dynamic x

## Outputs

- `comparison_levels.csv`: case/quantity/DOF means, seed spread, RAFT values and differences.
- `per_seed_levels.csv`: individual source channels and results.
- Figures: one per condition and export family.
