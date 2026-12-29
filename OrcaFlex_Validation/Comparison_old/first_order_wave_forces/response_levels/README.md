# Preliminary OrcaFlex / RAFT response comparison

Compared 1 conditions, 1 case/export combinations, and 36 seed/channel levels.

Irregular cases compare Welch spectral standard deviation integrated over the common RAFT/OrcaFlex frequency band. Regular cases compare fitted harmonic amplitudes at 1/Tp against a RAFT JONSWAP component scaled by measured wave amplitude (or nominal H/2 when unavailable). Error bars are the sample standard deviation across seeds; single-seed error bars are zero, not uncertainty estimates.

Only the VolTurnUS platform export is compared with RAFT platform DOFs. Displacement uses OrcaFlex Primary WF channels; translational velocity and acceleration use global components, and angular rates and accelerations use body-axis components converted from radians to degrees. No point transformation is applied. Verify frames, axes, wave heading, and filtering before interpreting differences.

RAFT is a parked-turbine frequency-domain reference with zero wind for this case; OrcaFlex random seeds are not reproduced. Run-specific wave settings and transient treatment remain unverified. Mooring added-mass and drag coefficients are aligned in the RAFT runner, but OrcaFlex separates structural OD from hydrodynamic drag diameter while RAFT uses one diameter field, so the models are not fully equivalent.

Existing RAFT spectra are frequency-limited. Acceleration is especially sensitive to the missing high-frequency response, so band-limited levels are not total acceleration. The frequency cutoff has not been convergence-tested. Percentage differences are omitted when the RAFT value is at most 1e-8 in the displayed units.

| Condition | RAFT max frequency [Hz] | Wave peak [Hz] | Peak in band | Conflicting spectrum labels |
|---|---:|---:|---|---|
| JONSWAP_gamma1_Dir30_Hs2.375m_Tp18.875s_first_order_no_wind | 0.1000 | 0.0530 | yes | no |

A wave peak outside the RAFT band means the comparison excludes the peak; conflicting spectrum labels require checking the original simulation setup.

## Representative Platform Levels

Platform-only levels: Primary WF displacement and platform global translational/body angular acceleration. Differences are OrcaFlex minus RAFT, relative to RAFT. All values are preliminary.

| Condition | Export | Quantity | DOF | Unit | OrcaFlex mean | RAFT | Difference [%] |
|---|---|---|---|---|---:|---:|---:|
| JONSWAP_gamma1_Dir30_Hs2.375m_Tp18.875s_first_order_no_wind | VolTurnUS | displacement | surge | m | 0.4556 | 0.4413 | 3.2 |
| JONSWAP_gamma1_Dir30_Hs2.375m_Tp18.875s_first_order_no_wind | VolTurnUS | displacement | heave | m | 1.051 | 0.7672 | 36.9 |
| JONSWAP_gamma1_Dir30_Hs2.375m_Tp18.875s_first_order_no_wind | VolTurnUS | displacement | pitch | deg | 0.4295 | 0.6942 | -38.1 |
| JONSWAP_gamma1_Dir30_Hs2.375m_Tp18.875s_first_order_no_wind | VolTurnUS | acceleration | surge | m/s^2 | 0.04824 | 0.06041 | -20.1 |
| JONSWAP_gamma1_Dir30_Hs2.375m_Tp18.875s_first_order_no_wind | VolTurnUS | acceleration | heave | m/s^2 | 0.08675 | 0.1035 | -16.1 |
| JONSWAP_gamma1_Dir30_Hs2.375m_Tp18.875s_first_order_no_wind | VolTurnUS | acceleration | pitch | deg/s^2 | 0.02203 | 0.04599 | -52.1 |

## Repeated Histories

The following seed-labeled files have effectively identical Dynamic x time histories (absolute and relative tolerances 1e-8). This does not establish that other channels are identical, but the seeds must not be assumed independent without checking the source simulations.

No repeated Dynamic x histories detected at these tolerances.

## Outputs

- `comparison_levels.csv`: case/quantity/DOF means, seed spread, RAFT values and differences.
- `per_seed_levels.csv`: individual source channels and results.
- Figures: one per condition and export family.
