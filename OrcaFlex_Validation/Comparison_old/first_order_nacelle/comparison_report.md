# First-order nacelle comparison: RAFT vs OrcaFlex

OrcaFlex input: `C:\Users\Z00565RD\OneDrive - Siemens Energy\Documents\DTU Special Course 2026\RAFT\OrcaFlex_Validation\JONSWAP_gamma1_Dir0_Hs2.375m_Tp18.875s\first order only\Nacelle_Dir0_Hs2.375m_Tp18.875s_1.csv`
RAFT design: `C:\Users\Z00565RD\OneDrive - Siemens Energy\Documents\DTU Special Course 2026\RAFT\designs\VolturnUS-S_OrcaFlex.yaml`
Record: 6001 samples from 0.000 to 600.000 s; 
sample interval 0.100000 s.
RAFT case: Hs=2.375 m, Tp=18.875 s, gamma=1, 
wind=0 m/s; heading=0 deg.
RAFT grid: 0.0005 to 0.159 Hz.
RAFT mooring mode: 0.

## Interpretation

- OrcaFlex `Dynamic` motion and local acceleration are compared.
  Absolute position and total RMS are separate from dynamic StdDev.
- RAFT spectra come from complex frequency responses. Rotations and
  angular accelerations are converted from radians to degrees.
- Band-limited StdDev uses the common RAFT/OrcaFlex frequency range.
- RAFT is frequency-domain; it does not reproduce OrcaFlex phases.
- Nacelle reference point and axes are not proven identical. Treat 
  angular results as diagnostic: OrcaFlex pitch variability is much 
  larger than RAFT hub pitch in this run.
- The RAFT design disables potential-flow member modeling, limiting 
  hydrodynamic equivalence.
- Low-frequency non-stationarity may affect full-record statistics; 
  inspect PSD and time histories before interpreting differences.

## Statistics

| Quantity | DOF | Units | OF mean | OF full-record StdDev | OF total RMS | OF band StdDev | RAFT band StdDev | Difference |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| displacement | surge | m | -0.021313 | 1.11224 | 1.11244 | 1.30423 | 2.66163 | -1.3574 |
| displacement | sway | m | -0.000274637 | 0.00181252 | 0.00183321 | 0.00170189 | 2.76518e-09 | 0.00170189 |
| displacement | heave | m | 3.53786e-05 | 0.735403 | 0.735403 | 0.87591 | 0.728459 | 0.147451 |
| displacement | roll | deg | 0.00089665 | 0.048015 | 0.0480234 | 0.0393233 | 1.77007e-11 | 0.0393233 |
| displacement | pitch | deg | -0.0318781 | 21.6906 | 21.6906 | 25.3593 | 0.0162666 | 25.343 |
| displacement | yaw | deg | -0.000275215 | 0.145307 | 0.145307 | 0.096635 | 1.63417e-13 | 0.096635 |
| acceleration | surge | m/s^2 | -0.000515751 | 0.0896835 | 0.0896849 | 0.097681 | 0.192595 | -0.0949137 |
| acceleration | sway | m/s^2 | -3.66161e-07 | 0.00157896 | 0.00157896 | 8.64381e-05 | 1.71808e-10 | 8.6438e-05 |
| acceleration | heave | m/s^2 | -0.000796803 | 0.0758361 | 0.0758402 | 0.088741 | 0.0998285 | -0.0110875 |
| acceleration | roll | deg/s^2 | -1.83082e-07 | 0.00476246 | 0.00476246 | 3.67626e-05 | 1.09965e-12 | 3.67626e-05 |
| acceleration | pitch | deg/s^2 | -0.000316194 | 0.0360508 | 0.0360521 | 0.0386812 | 0.00109626 | 0.037585 |
| acceleration | yaw | deg/s^2 | -1.19017e-08 | 0.00263111 | 0.00263111 | 2.6742e-05 | 1.02754e-14 | 2.6742e-05 |

## Figures

- `nacelle_displacement_psd.png`
- `nacelle_displacement_std_comparison.png`
- `nacelle_acceleration_psd.png`
- `nacelle_acceleration_std_comparison.png`
