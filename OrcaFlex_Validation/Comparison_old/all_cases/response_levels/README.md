# Preliminary OrcaFlex / RAFT response comparison

Compared 6 conditions, 12 case/export combinations, and 966 seed/channel levels.

Irregular cases compare Welch spectral standard deviation integrated over the common RAFT/OrcaFlex frequency band. Regular cases compare fitted harmonic amplitudes at 1/Tp against a RAFT JONSWAP component scaled by measured wave amplitude (or nominal H/2 when unavailable). Error bars are the sample standard deviation across seeds; single-seed error bars are zero, not uncertainty estimates.

Motion uses Dynamic and Primary WF channels separately. Translation velocity and acceleration are global components; angular rates and accelerations are body-axis components converted from radians to degrees. RAFT is a linear platform-reference response; no point transformation is applied. Export reference points, axes and filtering must be verified before interpreting differences. Turbine and floater exports are shown separately and are not assumed equivalent.

RAFT uses a parked turbine and an assumed 17.1 m/s wind input except no-wind filenames. OrcaFlex run-specific wind, controller, wave settings, heading conventions, and transient treatment are not verified. The RAFT and OrcaFlex models are not matched sufficiently to establish validation.

Existing RAFT spectra are frequency-limited. Acceleration is especially sensitive to the missing high-frequency response, so band-limited levels are not total acceleration. The frequency cutoff has not been convergence-tested. Percentage differences are omitted when the RAFT value is at most 1e-8 in the displayed units.

| Condition | RAFT max frequency [Hz] | Wave peak [Hz] | Peak in band | Conflicting spectrum labels |
|---|---:|---:|---|---|
| JONSWAP_gamma1_Dir0_Hs1.875m_Tp21.125s_wind | 0.1500 | 0.0473 | yes | no |
| JONSWAP_gamma1_Dir0_Hs2.375m_Tp18.875s_wind | 0.1500 | 0.0530 | yes | no |
| JONSWAP_gamma1_Dir30_Hs2.375m_Tp18.875s_wind | 0.1500 | 0.0530 | yes | no |
| Regular_Dir0_Hs0.5395_Tp16_no_wind | 0.1500 | 0.0625 | yes | no |
| Regular_Dir0_Hs0.5395_Tp16_wind | 0.1500 | 0.0625 | yes | no |
| Regular_Dir0_Hs2.125_Tp6.375_wind | 0.1500 | 0.1569 | NO | yes |

A wave peak outside the RAFT band means the comparison excludes the peak; conflicting spectrum labels require checking the original simulation setup.

## Representative Platform Levels

Dynamic displacement and direct global translational/body angular acceleration, using the VolTurnUS export where available and floater otherwise. Differences are OrcaFlex minus RAFT, relative to RAFT. All values are preliminary.

| Condition | Export | Quantity | DOF | Unit | OrcaFlex mean | RAFT | Difference [%] |
|---|---|---|---|---|---:|---:|---:|
| JONSWAP_gamma1_Dir0_Hs1.875m_Tp21.125s_wind | VolTurnUS | displacement | surge | m | 0.5216 | 0.4408 | 18.3 |
| JONSWAP_gamma1_Dir0_Hs1.875m_Tp21.125s_wind | VolTurnUS | displacement | heave | m | 0.3969 | 0.6039 | -34.3 |
| JONSWAP_gamma1_Dir0_Hs1.875m_Tp21.125s_wind | VolTurnUS | displacement | pitch | deg | 0.284 | 1.225 | -76.8 |
| JONSWAP_gamma1_Dir0_Hs1.875m_Tp21.125s_wind | VolTurnUS | acceleration | surge | m/s^2 | 0.04458 | 0.05269 | -15.4 |
| JONSWAP_gamma1_Dir0_Hs1.875m_Tp21.125s_wind | VolTurnUS | acceleration | heave | m/s^2 | 0.04189 | 0.07818 | -46.4 |
| JONSWAP_gamma1_Dir0_Hs1.875m_Tp21.125s_wind | VolTurnUS | acceleration | pitch | deg/s^2 | 0.02175 | 0.0777 | -72.0 |
| JONSWAP_gamma1_Dir0_Hs2.375m_Tp18.875s_wind | VolTurnUS | displacement | surge | m | 0.5594 | 0.4952 | 13.0 |
| JONSWAP_gamma1_Dir0_Hs2.375m_Tp18.875s_wind | VolTurnUS | displacement | heave | m | 0.6113 | 0.7352 | -16.9 |
| JONSWAP_gamma1_Dir0_Hs2.375m_Tp18.875s_wind | VolTurnUS | displacement | pitch | deg | 0.2263 | 0.9172 | -75.3 |
| JONSWAP_gamma1_Dir0_Hs2.375m_Tp18.875s_wind | VolTurnUS | acceleration | surge | m/s^2 | 0.06102 | 0.0714 | -14.5 |
| JONSWAP_gamma1_Dir0_Hs2.375m_Tp18.875s_wind | VolTurnUS | acceleration | heave | m/s^2 | 0.06823 | 0.1007 | -32.2 |
| JONSWAP_gamma1_Dir0_Hs2.375m_Tp18.875s_wind | VolTurnUS | acceleration | pitch | deg/s^2 | 0.0287 | 0.06147 | -53.3 |
| JONSWAP_gamma1_Dir30_Hs2.375m_Tp18.875s_wind | VolTurnUS | displacement | surge | m | 0.513 | 0.428 | 19.8 |
| JONSWAP_gamma1_Dir30_Hs2.375m_Tp18.875s_wind | VolTurnUS | displacement | heave | m | 0.6129 | 0.7416 | -17.4 |
| JONSWAP_gamma1_Dir30_Hs2.375m_Tp18.875s_wind | VolTurnUS | displacement | pitch | deg | 0.1822 | 0.7859 | -76.8 |
| JONSWAP_gamma1_Dir30_Hs2.375m_Tp18.875s_wind | VolTurnUS | acceleration | surge | m/s^2 | 0.0489 | 0.05911 | -17.3 |
| JONSWAP_gamma1_Dir30_Hs2.375m_Tp18.875s_wind | VolTurnUS | acceleration | heave | m/s^2 | 0.06782 | 0.1016 | -33.2 |
| JONSWAP_gamma1_Dir30_Hs2.375m_Tp18.875s_wind | VolTurnUS | acceleration | pitch | deg/s^2 | 0.02336 | 0.05233 | -55.4 |
| Regular_Dir0_Hs0.5395_Tp16_no_wind | floater | displacement | surge | m | 0.1986 | 0.214 | -7.2 |
| Regular_Dir0_Hs0.5395_Tp16_no_wind | floater | displacement | heave | m | 0.1525 | 0.2595 | -41.2 |
| Regular_Dir0_Hs0.5395_Tp16_no_wind | floater | displacement | pitch | deg | 0.02705 | 0.05294 | -48.9 |
| Regular_Dir0_Hs0.5395_Tp16_no_wind | floater | acceleration | surge | m/s^2 | 0.0307 | 0.033 | -7.0 |
| Regular_Dir0_Hs0.5395_Tp16_no_wind | floater | acceleration | heave | m/s^2 | 0.02346 | 0.04002 | -41.4 |
| Regular_Dir0_Hs0.5395_Tp16_no_wind | floater | acceleration | pitch | deg/s^2 | 0.004174 | 0.008164 | -48.9 |
| Regular_Dir0_Hs0.5395_Tp16_wind | floater | displacement | surge | m | 0.2086 | 0.2139 | -2.5 |
| Regular_Dir0_Hs0.5395_Tp16_wind | floater | displacement | heave | m | 0.1525 | 0.2595 | -41.2 |
| Regular_Dir0_Hs0.5395_Tp16_wind | floater | displacement | pitch | deg | 0.0213 | 0.05293 | -59.8 |
| Regular_Dir0_Hs0.5395_Tp16_wind | floater | acceleration | surge | m/s^2 | 0.03081 | 0.03299 | -6.6 |
| Regular_Dir0_Hs0.5395_Tp16_wind | floater | acceleration | heave | m/s^2 | 0.02354 | 0.04001 | -41.2 |
| Regular_Dir0_Hs0.5395_Tp16_wind | floater | acceleration | pitch | deg/s^2 | 0.002848 | 0.008162 | -65.1 |
| Regular_Dir0_Hs2.125_Tp6.375_wind | floater | displacement | surge | m | 0.9232 | 0.133 | 594.2 |
| Regular_Dir0_Hs2.125_Tp6.375_wind | floater | displacement | heave | m | 0.07297 | 0.06662 | 9.5 |
| Regular_Dir0_Hs2.125_Tp6.375_wind | floater | displacement | pitch | deg | 0.3795 | 0.06126 | 519.4 |
| Regular_Dir0_Hs2.125_Tp6.375_wind | floater | acceleration | surge | m/s^2 | 0.05401 | 0.09677 | -44.2 |
| Regular_Dir0_Hs2.125_Tp6.375_wind | floater | acceleration | heave | m/s^2 | 0.02585 | 0.0414 | -37.6 |
| Regular_Dir0_Hs2.125_Tp6.375_wind | floater | acceleration | pitch | deg/s^2 | 0.03578 | 0.04172 | -14.2 |

## Repeated Histories

The following seed-labeled files have effectively identical Dynamic x time histories (absolute and relative tolerances 1e-8). This does not establish that other channels are identical, but the seeds must not be assumed independent without checking the source simulations.

- JONSWAP_gamma1_Dir0_Hs1.875m_Tp21.125s_wind / IEA15MW: seed 2 matches seed 1 in Dynamic x
- JONSWAP_gamma1_Dir0_Hs1.875m_Tp21.125s_wind / VolTurnUS: seed 2 matches seed 1 in Dynamic x
- JONSWAP_gamma1_Dir0_Hs1.875m_Tp21.125s_wind / IEA15MW: seed 3 matches seed 1 in Dynamic x
- JONSWAP_gamma1_Dir0_Hs1.875m_Tp21.125s_wind / VolTurnUS: seed 3 matches seed 1 in Dynamic x
- JONSWAP_gamma1_Dir0_Hs1.875m_Tp21.125s_wind / IEA15MW: seed 4 matches seed 1 in Dynamic x
- JONSWAP_gamma1_Dir0_Hs1.875m_Tp21.125s_wind / VolTurnUS: seed 4 matches seed 1 in Dynamic x
- JONSWAP_gamma1_Dir0_Hs1.875m_Tp21.125s_wind / IEA15MW: seed 5 matches seed 1 in Dynamic x
- JONSWAP_gamma1_Dir0_Hs1.875m_Tp21.125s_wind / VolTurnUS: seed 5 matches seed 1 in Dynamic x
- JONSWAP_gamma1_Dir0_Hs1.875m_Tp21.125s_wind / IEA15MW: seed 6 matches seed 1 in Dynamic x
- JONSWAP_gamma1_Dir0_Hs1.875m_Tp21.125s_wind / VolTurnUS: seed 6 matches seed 1 in Dynamic x
- JONSWAP_gamma1_Dir0_Hs2.375m_Tp18.875s_wind / IEA15MW: seed 3 matches seed 1 in Dynamic x
- JONSWAP_gamma1_Dir0_Hs2.375m_Tp18.875s_wind / VolTurnUS: seed 3 matches seed 1 in Dynamic x
- JONSWAP_gamma1_Dir30_Hs2.375m_Tp18.875s_wind / IEA15MW: seed 2 matches seed 1 in Dynamic x
- JONSWAP_gamma1_Dir30_Hs2.375m_Tp18.875s_wind / VolTurnUS: seed 2 matches seed 1 in Dynamic x
- JONSWAP_gamma1_Dir30_Hs2.375m_Tp18.875s_wind / IEA15MW: seed 3 matches seed 1 in Dynamic x
- JONSWAP_gamma1_Dir30_Hs2.375m_Tp18.875s_wind / VolTurnUS: seed 3 matches seed 1 in Dynamic x
- Regular_Dir0_Hs0.5395_Tp16_wind / IEA15MW: seed 2 matches seed 1 in Dynamic x
- Regular_Dir0_Hs0.5395_Tp16_wind / floater: seed 2 matches seed 1 in Dynamic x
- Regular_Dir0_Hs0.5395_Tp16_wind / IEA15MW: seed 3 matches seed 1 in Dynamic x
- Regular_Dir0_Hs0.5395_Tp16_wind / floater: seed 3 matches seed 1 in Dynamic x
- Regular_Dir0_Hs0.5395_Tp16_wind / IEA15MW: seed 4 matches seed 1 in Dynamic x
- Regular_Dir0_Hs0.5395_Tp16_wind / floater: seed 4 matches seed 1 in Dynamic x
- Regular_Dir0_Hs0.5395_Tp16_wind / IEA15MW: seed 5 matches seed 1 in Dynamic x
- Regular_Dir0_Hs0.5395_Tp16_wind / floater: seed 5 matches seed 1 in Dynamic x
- Regular_Dir0_Hs0.5395_Tp16_wind / IEA15MW: seed 6 matches seed 1 in Dynamic x
- Regular_Dir0_Hs0.5395_Tp16_wind / floater: seed 6 matches seed 1 in Dynamic x

## Outputs

- `comparison_levels.csv`: case/quantity/DOF means, seed spread, RAFT values and differences.
- `per_seed_levels.csv`: individual source channels and results.
- Figures: one per condition and export family.
