"""RAFT side of the MSc benchmark against OrcaFlex (see msc_benchmark_reproduction_guide.md).

IEA 15 MW / VolturnUS-S, rigid body, parked and without wind, first-order waves only,
JONSWAP gamma = 1, 5000 frequencies from 0 to 4 Hz. The mooring is replaced by a
linear 6x6 stiffness matrix and a mean force from a quasi-static elastic catenary
(no MoorPy), built from the line data in the design YAML.

Run from the repository root:

    python OrcaFlex_Validation/Analysis/raft_msc_benchmark.py
"""

import argparse
import csv
from pathlib import Path

import numpy as np
import yaml
from scipy.optimize import brentq

import raft

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DESIGN = REPO_ROOT / "designs" / "VolturnUS-S.yaml"
DEFAULT_OUTPUT = REPO_ROOT / "OrcaFlex_Validation" / "Comparison" / "msc_benchmark"

DF_HZ = 0.0008
MAX_FREQ_HZ = 4.0
EXPECTED_NW = 5000

# (name, Hs [m], Tp [s], gamma, heading [deg])
SEA_STATES = [
    ("case1", 2.00, 7.0, 1.0, 0.0),
    ("case2", 2.00, 11.0, 1.0, 0.0),
    ("case3", 2.25, 16.0, 1.0, 0.0),
]

CASE_KEYS = [
    "wind_speed", "wind_heading", "turbulence", "turbine_status", "yaw_misalign",
    "wave_spectrum", "wave_period", "wave_height", "wave_heading", "wave_gamma",
]


# ----- simple mooring (quasi-static elastic catenary, seabed without friction) -----

def catenary_forces(x_span, z_span, length, w, EA):
    """Fairlead horizontal and vertical tension (H, V) [N] for a given span and fairlead height."""

    def xz(H, V):
        if V >= w * length:  # fully suspended
            a, b = V / H, (V - w * length) / H
            x = H / w * (np.arcsinh(a) - np.arcsinh(b)) + H * length / EA
            z = H / w * (np.sqrt(1 + a**2) - np.sqrt(1 + b**2)) + (V * length - 0.5 * w * length**2) / EA
        else:  # part of the line rests on the seabed
            x = (length - V / w) + H / w * np.arcsinh(V / H) + H * length / EA
            z = H / w * (np.sqrt(1 + (V / H) ** 2) - 1) + V**2 / (2 * EA * w)
        return x, z

    def V_of_H(H):
        f = lambda V: xz(H, V)[1] - z_span
        hi = w * length
        while f(hi) < 0:
            hi *= 2
        return brentq(f, 1e-9, hi, xtol=1e-9)

    H = brentq(lambda H: xz(H, V_of_H(H))[0] - x_span, 1.0, 1e9, xtol=1e-6)
    return H, V_of_H(H)


def simple_mooring(design, step=0.5):
    """Return the 6x6 stiffness [N/m, N, Nm] and 6-vector mean force about the PRP."""
    mooring = design["mooring"]
    rho = design["site"].get("rho_water", 1025.0)
    g = design["site"].get("g", 9.81)
    points = {p["name"]: p for p in mooring["points"]}
    line_types = {t["name"]: t for t in mooring["line_types"]}

    K6 = np.zeros((6, 6))
    F6 = np.zeros(6)
    for line in mooring["lines"]:
        lt = line_types[line["type"]]
        w = (float(lt["mass_density"]) - np.pi / 4 * float(lt["diameter"]) ** 2 * rho) * g
        EA, length = float(lt["stiffness"]), float(line["length"])  # PyYAML reads "3270e6" as a string
        anchor = np.array(points[line["endA"]]["location"], float)
        r = np.array(points[line["endB"]]["location"], float)  # fairlead relative to the PRP

        radial = r[:2] - anchor[:2]
        x_span = np.linalg.norm(radial)
        u = np.array([*(radial / x_span), 0.0])
        t = np.array([-u[1], u[0], 0.0])
        ez = np.array([0.0, 0.0, 1.0])
        z_span = r[2] - anchor[2]

        H, V = catenary_forces(x_span, z_span, length, w, EA)
        Hx = catenary_forces(x_span + step, z_span, length, w, EA)
        Hx_ = catenary_forces(x_span - step, z_span, length, w, EA)
        Hz = catenary_forces(x_span, z_span + step, length, w, EA)
        Hz_ = catenary_forces(x_span, z_span - step, length, w, EA)
        k_rr = (Hx[0] - Hx_[0]) / (2 * step)
        k_rz = 0.5 * ((Hz[0] - Hz_[0]) + (Hx[1] - Hx_[1])) / (2 * step)
        k_zz = (Hz[1] - Hz_[1]) / (2 * step)
        k_tt = H / x_span

        K3 = (k_rr * np.outer(u, u) + k_tt * np.outer(t, t) + k_zz * np.outer(ez, ez)
              + k_rz * (np.outer(u, ez) + np.outer(ez, u)))
        skew = np.array([[0, -r[2], r[1]], [r[2], 0, -r[0]], [-r[1], r[0], 0]])
        T = np.hstack([np.eye(3), -skew])  # fairlead translation from platform motion
        K6 += T.T @ K3 @ T

        F = -H * u - V * ez  # line pull on the platform
        K6[3:, 3:] += np.dot(F, r) * np.eye(3) - np.outer(r, F)  # pretension (geometric) term
        F6 += np.concatenate([F, np.cross(r, F)])

    return K6, F6


# ----- RAFT run and post-processing -----

def build_design(design_path, sea_states=SEA_STATES):
    with design_path.open(encoding="utf-8") as handle:
        design = yaml.load(handle, Loader=yaml.FullLoader)
    design["settings"].update(min_freq=DF_HZ, max_freq=MAX_FREQ_HZ)
    design["cases"] = {
        "keys": CASE_KEYS,
        "data": [
            [0.0, 0.0, 0.0, "parked", 0.0, "JONSWAP", Tp, Hs, head, gamma]
            for _, Hs, Tp, gamma, head in sea_states
        ],
    }
    return design


def statistics(metrics, w, h_hub):
    """Standard deviations of platform (PRP) and nacelle motion and acceleration."""
    df = (w[1] - w[0]) / (2 * np.pi)
    X = {n: metrics[f"{n}_RA"][0] for n in ("surge", "sway", "heave")}
    X.update({n: metrics[f"{n}_RA"][0] * (np.pi / 180) for n in ("roll", "pitch", "yaw")})  # [rad]; np.deg2rad rejects complex
    X["nac_surge"] = X["surge"] + h_hub * X["pitch"]
    X["nac_heave"] = X["heave"]

    std = lambda a: float(np.sqrt(0.5 * np.sum(np.abs(a) ** 2)))
    rows = {}
    for name, amp in X.items():
        angular = name in ("roll", "pitch", "yaw")
        scale = np.rad2deg(1.0) if angular else 1.0
        rows[f"{name}_std"] = std(amp) * scale
        rows[f"{name}_acc_std"] = std(w**2 * amp) * scale
    psd = {name: 0.5 * np.abs(amp) ** 2 / df for name, amp in X.items()}
    psd["nac_surge_acc"] = 0.5 * np.abs(w**2 * X["nac_surge"]) ** 2 / df
    return rows, psd


def run(design_path, output_dir, display=0, case_name=None):
    sea_states = [
        state for state in SEA_STATES
        if case_name is None or state[0] == case_name
    ]
    if not sea_states:
        raise ValueError(f"Unknown benchmark case: {case_name}")
    design = build_design(design_path, sea_states)
    K_moor, F_moor = simple_mooring(design)
    design.pop("mooring")  # no MoorPy system

    model = raft.Model(design)
    if model.nw != EXPECTED_NW:
        raise ValueError(f"Expected {EXPECTED_NW} frequencies, got {model.nw}.")
    fowt = model.fowtList[0]
    fowt.C_moor[:6, :6] = K_moor
    fowt.F_moor0[:6] = F_moor

    model.analyzeCases(display=display, progress=True)

    w = np.asarray(model.results["freq_rad"])
    h_hub = float(design["turbine"]["hHub"])
    output_dir.mkdir(parents=True, exist_ok=True)

    # Keep the raw complex response so a post-processing error does not cost a rerun.
    np.savez(
        output_dir / f"raft_raw_{case_name or 'all'}.npz",
        w=w,
        **{f"{s[0]}_{n}_RA": model.results["case_metrics"][i][0][f"{n}_RA"][0]
           for i, s in enumerate(sea_states)
           for n in ("surge", "sway", "heave", "roll", "pitch", "yaw")},
    )

    summary = []
    for i, (name, Hs, Tp, gamma, head) in enumerate(sea_states):
        metrics = model.results["case_metrics"][i][0]
        rows, psd = statistics(metrics, w, h_hub)
        summary.append({"case": name, "Hs_m": Hs, "Tp_s": Tp, "gamma": gamma, "heading_deg": head, **rows})

        with (output_dir / f"{name}_psd.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            keys = list(psd)
            writer.writerow(["freq_hz", *[f"{k}_psd" for k in keys]])
            for iw, f in enumerate(w / (2 * np.pi)):
                writer.writerow([f, *[psd[k][iw] for k in keys]])

    summary_name = f"raft_summary_{case_name}.csv" if case_name else "raft_summary.csv"
    with (output_dir / summary_name).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    np.savetxt(output_dir / "mooring_stiffness_6x6.csv", K_moor, delimiter=",")
    np.savetxt(output_dir / "mooring_mean_force.csv", F_moor, delimiter=",")

    return summary, K_moor, F_moor


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--design", type=Path, default=DEFAULT_DESIGN)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--display", type=int, default=0)
    parser.add_argument(
        "--case", choices=tuple(state[0] for state in SEA_STATES),
        help="Run only one sea state; defaults to all three cases.",
    )
    args = parser.parse_args()

    summary, K_moor, F_moor = run(
        args.design, args.output, args.display, args.case
    )

    np.set_printoptions(precision=3, linewidth=140)
    print("Mooring stiffness [N/m, N, Nm]:\n", K_moor)
    print("Mooring mean force [N, Nm]:", F_moor)
    for row in summary:
        print(f"\n{row['case']}: Hs={row['Hs_m']} m, Tp={row['Tp_s']} s")
        for key, value in row.items():
            if key.endswith("_std"):
                print(f"  {key:18s} {value:.4e}")
    print(f"\nResults written to {args.output}")


if __name__ == "__main__":
    main()
