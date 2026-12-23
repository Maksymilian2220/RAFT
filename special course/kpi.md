# Workability KPIs and Implemented Constraints

This note documents the criteria implemented by [`workability.py`](./workability.py), their units and provenance, and important assumptions. These are screening criteria for the current RAFT analysis; they should not be read as a certification or a complete demonstration of compliance with a standard.

## Implemented criteria

The script uses standard gravity \(g = 9.81\ \mathrm{m/s^2}\). Acceleration limits expressed below in g are converted to SI units in the script.

| KPI | Implemented limit | How it is evaluated | Provenance and status |
|---|---:|---|---|
| Nacelle horizontal acceleration | \(0.04g = 0.3924\ \mathrm{m/s^2}\) RMS | Resultant of the x- and y-direction nacelle RMS accelerations: \(\sqrt{a_x^2+a_y^2}\). | Labeled in the code as a “Transit Passenger” screening limit. The code does not identify a standard, clause, or source for the numerical value. Treat it as a project screening assumption pending confirmation. |
| Nacelle vertical acceleration | \(0.05g = 0.4905\ \mathrm{m/s^2}\) RMS | Vertical nacelle RMS acceleration. | Labeled in the code as a “Transit Passenger” screening limit. The code does not identify a standard, clause, or source for the numerical value. Treat it as a project screening assumption pending confirmation. |
| Platform low-frequency horizontal acceleration | \(0.04g = 0.3924\ \mathrm{m/s^2}\) RMS | Resultant surge/sway acceleration integrated over 0.063–1 Hz. | The frequency band is the band addressed by **ISO 6897:1984**, *Guidelines for the evaluation of the response of occupants of fixed structures, especially buildings and offshore structures, to low-frequency horizontal motion*. The numerical \(0.04g\) threshold is explicitly user-selected in the code; it is **not** represented as ISO 6897’s frequency-dependent criterion. |
| Boat-landing horizontal acceleration | \(0.04g = 0.3924\ \mathrm{m/s^2}\) RMS | Resultant horizontal acceleration at the configured boat-landing point. | Project screening limit; no standard or clause is identified in the code. |
| Boat-landing vertical acceleration | \(0.05g = 0.4905\ \mathrm{m/s^2}\) RMS | Vertical acceleration at the configured boat-landing point. | Project screening limit; no standard or clause is identified in the code. |

ISO's stated subject is occupant response to **horizontal motion** in the 0.063–1 Hz range. It does not, by that scope alone, substantiate the vertical limits or the numerical thresholds above. Consult the applicable licensed standard and agree the correct occupancy/use category and response measure before claiming ISO conformity.

## Pass/fail and annual workability

- Each KPI passes when its calculated RMS value is less than or equal to its limit.
- The nacelle group passes only if both nacelle limits pass; the platform group passes if its low-frequency horizontal limit passes; the boat-landing group passes only if both boat-landing limits pass.
- A sea-state case is classified as workable only when all three groups pass.
- Per-case probabilities are used to estimate workable and non-workable hours on an 8,760-hour year basis. Probabilities are not renormalized: hours not represented by retained valid wave bins remain unclassified rather than being allocated to workable or non-workable time.

## Calculation and modeling assumptions

- The platform criterion uses RAFT surge and sway response spectra. The script integrates acceleration PSD over the selected frequency band and combines the two RMS components by root-sum-square. The calculation is spectral RMS, not a peak, maximum, or service-window extreme.
- Nacelle KPIs use RAFT's `AxRNA_std`, `AyRNA_std`, and `AzRNA_std` values; the horizontal KPI combines the two horizontal RMS values by root-sum-square.
- Boat-landing acceleration is calculated from RAFT translational and rotational responses at `BOAT_LANDING_POINT_M`, relative to RAFT's platform reference point. Rotation is converted from degrees to radians in the point-motion calculation.
- `BOAT_LANDING_POINT_M` is currently `(0.0, 0.0, 0.0)`, a provisional point at the platform reference point. Replace it with the actual boat-landing coordinates before interpreting the result as a local boat-landing KPI.
- The boat-landing calculation is platform-side only. It does not model CTV/vessel motion, relative motion between vessel and floater, or a transfer-system response.
- The configured load cases use a steady 10 m/s wind, zero turbulence, parked turbine, aligned headings, and JONSWAP wave cases. Results and workability estimates are conditional on these modeling choices and the supplied metocean distribution.

## Standards reference

- [ISO 6897:1984 — Guidelines for the evaluation of the response of occupants of fixed structures, especially buildings and offshore structures, to low-frequency horizontal motion (0.063 to 1 Hz)](https://www.iso.org/obp/ui/en/#!iso:std:13419:en).

No specific source standard is cited in the implementation for the “Transit Passenger” limits or boat-landing limits. Confirm and document their intended source, applicability, measurement location, and response definition before using them as acceptance criteria.
