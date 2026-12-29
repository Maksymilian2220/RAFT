# RAFT vs. OrcaFlex: Master Comparison & Validation Guide

This guide combines the mathematical formulation of **RAFT** (Response Amplitudes of Floating Turbines, from `raft/raft_model.py`, `raft/raft_fowt.py`, and `raft/helpers.py`) with **OrcaFlex** (mapped to the **IEA 15 MW / VolturnUS-S** semi-submersible configuration), alongside the practical setup steps, model sources, the exact 7-case validation matrix (`validation_matrix_7cases.csv`), and pitfalls identified from prior MSc benchmarking.

---

## 1. Where to Get the Reference Models (Starting from Scratch)

* **RAFT VolturnUS-S + IEA 15 MW Model:**
  * Clone or download NREL's official repository: `https://github.com/WISDEM/RAFT`
  * Inside `designs/` (or `examples/`), locate the VolturnUS-S / IEA 15 MW YAML input file (typically `IEA15MW_VolturnUS-S.yaml`), which contains the tuned member geometry, added mass, and drag coefficients from Hall et al. [26].
* **OrcaFlex VolturnUS-S + IEA 15 MW Model:**
  * Download the **VolturnUS-S semi-submersible** example model from Orcina's official Examples page (`orcina.com` → Support / Examples → Floating Offshore Wind / IEA 15 MW VolturnUS-S).
  * This includes the `.dat` file pre-loaded with Orcina's WAMIT potential-flow hydrodynamic database (1st-order load RAOs, added mass/damping, and 2nd-order `.12d` difference-frequency QTFs).

---

## 2. Solver & Hydrodynamic Comparison Table

| Feature / Mechanism | RAFT (Frequency-Domain) | OrcaFlex (VolturnUS-S Vessel Setup) |
| :--- | :--- | :--- |
| **Core Solver Domain** | Strictly **Frequency Domain (FD)** using complex amplitudes ($Z(\omega)\hat{\boldsymbol{\xi}} = \hat{\mathbf{F}}$). | Primarily nonlinear **Time Domain (TD)**, with a dedicated **Frequency Domain (FD)** solver option (solves Wave Frequency and Low Frequency regimes separately). |
| **Degrees of Freedom (DOFs)** | **6 platform DOFs** (plus optional reduced flexible tower/blade structural modes via $C_{elast}$). | **Calculated (6 DOF)** in both static equilibrium (`Included in static analysis: 6 DOF`) and dynamics (`Primary motion: Calculated (6 DOF)`). `Superimposed motion` is `None`. |
| **1st-Order Wave Loads** | Potential flow ($\hat{\mathbf{F}}_{BEM}$) + Strip-theory Morison inertia & dynamic pressure ($\hat{\mathbf{f}}_i$). | Enabled via **`Wave load (1st order)`** (BEM diffraction RAOs) + **`Morison elements`** tab (strip-theory inertia/drag). |
| **Added Mass & Radiation Damping** | Frequency-dependent $A_{BEM}(\omega)$ and $B_{BEM}(\omega)$ plus Morison inertia $A_{Morison}$. | Enabled via **`Added mass and damping`** (uses retardation functions/convolution in TD, or direct $A(\omega), B(\omega)$ with Kramers–Kronig extrapolation in FD). |
| **Viscous Drag & Extra Damping** | Iteratively linearized hydrodynamic drag ($B_{drag,lin}$) + linear damping ($B_{struc}, B_{aero}, B_{moor}$). | Quadratic drag on **`Morison elements`** (auto-linearized if running OrcaFlex FD) + **`Other damping`** (linear/quadratic user damping matrix). |
| **2nd-Order Difference-Frequency (Slow Drift)** | Controlled by `potSecOrder` (internal slender-body QTF `1` or external `.12d` file `2`). Sums spectral amplitudes **without relative phases**; shifts array by 1 bin. | Enabled via **`Wave drift load (2nd order)`**. Supports full QTFs (e.g., WAMIT `.12d`) or **Newman’s approximation**. Preserves component phases in TD; solves strictly in the Low-Frequency pass in FD. |
| **Mean Wave Drift Offset** | Computed from real QTF diagonal ($F_{mean} = 2\Delta\omega \sum S_j \Re\{Q^-_{jj}\}$) and applied to the static mean offset. | Automatically included in both static equilibrium and dynamic analysis whenever **`Wave drift load (2nd order)`** is checked. |
| **Wave Drift Damping** | Not explicitly separated as a standalone velocity-dependent damping term in the documented FD loop. | Explicitly enabled via **`Wave drift damping`** (modifies QTF diagonals based on low-frequency vessel velocity at low frequencies in surge/sway). |
| **2nd-Order Sum-Frequency (Springing/Ringing)** | **Not included** in this calculation path. | Unchecked (`Sum frequency load (2nd order)`), standard for semi-submersibles like VolturnUS-S (primarily relevant for TLPs). |
| **Double-Counting Prevention (1st vs. 2nd Order)** | Linear superposition of $\hat{\mathbf{F}}_1 + \hat{\mathbf{F}}_2$ in a single linearized impedance matrix $Z(\omega)$. | Controlled by **`Calculation mode`** + **`Primary motion is treated as`**:<br>• **`Filtering`** (selected): Low-pass filter (`Dividing period = 40.0 s`) splits WF and LF motion so raw QTFs are used unmodified.<br>• **`QTF modification`**: Subtracts common 2nd-order quadratic loads from input QTFs instead of filtering. |
| **Hydrostatic Stiffness** | Linear restoring matrix $C_{hydro}$ assembled at the platform reference point (PRP). | **`Calculate hydrostatic stiffness angles by: Orientation`** (uses true 3D instantaneous roll/pitch orientation rather than legacy small-angle subtraction). |
| **Aerodynamic & Wind Loads** | Turbulent wind excitation disabled in dynamic solve; steady/linearized rotor thrust offset and aerodynamic damping ($B_{aero}$) included in matrices. | **`Wind load`** unchecked on Vessel when an OrcaFlex **Turbine** object is attached (avoids double-counting rotor/tower wind drag). |
| **Statistics & Extreme Values** | Gaussian spectral moments: $\sigma_x$ from RMS sum, PSD from $\lvert\hat{x}\rvert^2/(2\Delta\omega)$, extrema estimated as $\bar{x} \pm 3\sigma_x$. | **TD:** Direct time-series statistics (simulated min/max, mean, `StdDev`, `RMS`, FFT PSD).<br>**FD:** Spectral moments (`StaticValue`, `StdDev`, PSD) analogous to RAFT. |
| **Nacelle / Hub Acceleration** | Rigid-body kinematics ($\hat{\mathbf{a}} = -\omega^2\hat{\mathbf{d}}$) plus static gravity projection ($\bar{a}_x = \lvert g\sin\theta_{pitch}\rvert$) added to $\pm 3\sigma_a$. | Computed at the Turbine hub/nacelle node; **`Local acceleration`** captures instantaneous geometric gravity projection ($\mathbf{g}$ in tilted frame) plus rotational accelerations. |

---

## 3. Potential Flow vs. Strip Theory Setup (Consistent Apples-to-Apples)

Do **not** split the VolturnUS-S into "primary column = potential flow" and "outer columns = strip theory." Apply **potential flow (BEM)** to the **entire submerged hull** (center column, 3 outer columns, and 3 pontoons) in both tools, and reserve strip-theory/Morison elements strictly for **viscous separation drag** ($C_d$) with added mass set to zero ($C_a = 0$) to avoid double-counting inertia.

### A. RAFT Configuration (`IEA15MW_VolturnUS-S.yaml`)
* Set **`potMod: True`** on all submerged hull members so **pyHams** computes full-hull diffraction and radiation.
* **Pure 1st-Order Baseline:** Set member drag coefficients (`cd`, `cd_ax`, `cd_end`) to `0`, `potSecOrder: 0`, and disable aerodynamics.
* **With Viscous Drag:** Restore tuned Hall et al. `cd` values while keeping `ca = 0` on members with `potMod: True`.
* **With 2nd-Order Slow Drift:** Set `potSecOrder: 2` and point `hydroPath` to the exact same WAMIT `.12d` QTF file used by OrcaFlex.

### B. OrcaFlex Configuration (`VolturnUS-S` Vessel)
* **`Calculation` tab:**
  * Check **`Wave load (1st order)`** and **`Added mass and damping`**.
  * Uncheck **`Sum frequency load (2nd order)`**, **`Current load`**, and **`Wind load`** on the vessel.
  * For **1st-order baseline**: uncheck `Wave drift load (2nd order)`, `Wave drift damping`, and `Other damping`.
  * For **2nd-order runs**: check `Wave drift load (2nd order)` with **`Calculation mode: Filtering`** and **`Dividing period (s): 40.0`**.
* **`Morison elements` tab:**
  * For **pure potential-flow baseline**: delete the attached elements or set normal/axial drag coefficients ($C_{dn}, C_{da}$) and added mass ($C_a$) to `0`.
  * For **viscous drag runs**: enable drag coefficients only (ensure Morison inertia does not double-count BEM added mass).
* **Rigid Tower:** Multiply the tower `Line type` stiffnesses ($EI_x, EI_y, EA, GJ$) by **$10^4$** while leaving mass per unit length unchanged. This shifts the tower natural frequency by $100\times$ without hurting implicit solver convergence.

---

## 4. Validation Matrix (`validation_matrix_7cases.csv`)

This 7-case matrix samples the entire physical regime of your site's metocean scatter diagram (from calm linear waves to steep diffraction waves, peak operational energy, near-resonance swell, and a severe ERA5 stress test):

| Rank | Role | `case_index` | $H_s$ [m] | $T_p$ [s] | Prob. | `surge_std` [m] | `heave_std` [m] | `pitch_std` [°] | Norm. Severity | Prob.-Weighted Severity | Notes |
| :-: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **1** | Top Probable (Calm Linear Baseline) | 25 | 0.125 | 9.875 | 0.01499 | 0.0098 | 0.0083 | 0.0037 | 0.0117 | 0.000175 | Pure linear baseline |
| **2** | Short-Period Steep Wave (Diffraction / QTF) | 461 | 1.875 | 6.125 | 0.00324 | 0.0677 | 0.0288 | 0.0244 | 0.0672 | 0.000217 | Steep wave ($H_s/L_p \approx 0.032$); high QTF drift |
| **3** | Top Critical (Peak Operational Energy) | 423 | 1.625 | 12.125 | 0.00347 | 0.1850 | 0.2495 | 0.0526 | 0.2572 | 0.000892 | Highest probability-weighted impact |
| **4** | Higher-$H_s$ Critical (Drag Linearization) | 485 | 1.875 | 12.125 | 0.00263 | 0.2135 | 0.2791 | 0.0608 | 0.2928 | 0.000769 | Tests linearized Morison drag vs. TD |
| **5** | Long-Period Swell (Near Resonance) | 435 | 1.625 | 15.125 | 0.00051 | 0.2551 | 0.4633 | 0.0996 | 0.4179 | 0.000213 | Approaches heave/pitch resonance |
| **6** | Workability Boundary (Operational Ceiling) | 594 | 2.375 | 12.125 | 0.00173 | 0.2705 | 0.3345 | 0.0774 | 0.3624 | 0.000628 | Upper edge of $H_s < 2.5\text{ m}$ window |
| **7** | Severe ERA5 Bin (`fallback_used = True`) | — | 3.625 | 11.125 | 0.00058 | — | — | — | — | — | `Hs 3.50-3.75 m; Tp 11.00-11.25 s` (run in RAFT too) |

---

## 5. Output Channel Mapping: `StdDev` vs. `RMS`

When comparing RAFT outputs (`*_std`) to OrcaFlex channels (`X`, `Y`, `Z`, `GX/GY/GZ velocity`, `x/y/z acceleration`), **never confuse `StdDev` ($\sigma$) with `RMS` ($\sqrt{\mu^2 + \sigma^2}$)**.

| Channel Group | RAFT Output (`*_std`) | OrcaFlex FD (`StdDev`) | OrcaFlex TD (`StdDev` vs. `RMS`) |
| :--- | :--- | :--- | :--- |
| **`X, Y, Z`** | **Std Dev ($\sigma$)** about mean offset ($\bar{x}$ reported separately). | **Std Dev ($\sigma$)** about `StaticValue` (equals dynamic RMS). | **`StdDev`** matches RAFT $\sigma$; **`RMS`** includes the global/mean position offset ($\sqrt{\mu^2 + \sigma^2}$). |
| **`Velocity` (`GX/GY/GZ`, `x/y/z`)** | **Std Dev ($\sigma$)** (zero mean $\implies \sigma = \text{RMS}$). | **Std Dev ($\sigma$)** (zero static value $\implies \sigma = \text{RMS}$). | **`StdDev` $\approx$ `RMS`** (assuming zero mean drift velocity). |
| **`Acceleration` (`GX/GY/GZ`, `x/y/z`)** | **Std Dev ($\sigma$)** (`AxRNA_std`, etc.) is pure dynamic; gravity tilt ($g\sin\theta$) is added separately into $\bar{a}$. | **Std Dev ($\sigma$)** is pure dynamic. Note: local `x/y/z acceleration` is kinematic relative to Earth (omits gravity tilt). | **`StdDev`** is pure dynamic; **`RMS`** includes any non-zero mean acceleration. (Use **`Local acceleration`** to include gravity tilt like an onboard IMU). |

---

## 6. Post-Processing & Benchmarking Rules (Avoiding MSc Thesis Pitfalls)

1. **Always compare `StdDev` to `StdDev`:** Compare mean offsets ($\mu$ vs. `StaticValue` / $\bar{x}$) separately so steady wind or mean wave drift offsets never pollute dynamic statistics.
2. **Compare PSDs Instead of Raw FFT Bin Amplitudes:** Convert both RAFT discrete amplitudes and OrcaFlex time series to **one-sided Power Spectral Density (PSD)** in $\text{m}^2/\text{Hz}$ or $\text{m}^2/(\text{rad/s})$ (e.g., via Welch's method for TD and $S_x(\omega_j) = |\hat{x}_j|^2 / (2\Delta\omega)$ for RAFT) to eliminate $\sqrt{\Delta f}$ bin-width scaling errors.
3. **Match Frequency Cutoffs:** Use identical $\omega_{\min}$, $\omega_{\max}$, and JONSWAP $\gamma$ in both tools so high-frequency wave tails don't artificially inflate acceleration ($\propto \omega^2$).
4. **Match Gravity-Tilt Conventions:** Be explicit about whether $g\sin\theta_{pitch}$ is included in nacelle surge acceleration (`Local acceleration` in OrcaFlex vs. $\bar{a}_x \pm 3\sigma_{a_x}$ in RAFT).
5. **Run Case 7 in RAFT:** Since Case 7 (`Hs = 3.625 m, Tp = 11.125 s`) came from the raw ERA5 preprocessing fallback bin, run that single sea state in RAFT to populate its `surge_std`, `heave_std`, and `pitch_std` baselines before plotting all 7 cases together.