"""Compare two RAFT hydro/mooring setups with OrcaFlex DOF time histories."""

from __future__ import annotations

import copy
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SPECIAL_COURSE = ROOT / "special course"
if str(SPECIAL_COURSE) not in sys.path:
    sys.path.insert(0, str(SPECIAL_COURSE))

import raft
from raft.helpers import JONSWAP

CASE_DIR = ROOT / "OrcaFlex_Validation" / "JONSWAP_gamma1_Dir0_Hs2.375m_Tp18.875s"
OUTPUT_DIR = ROOT / "OrcaFlex_Validation" / "Comparison" / "raft_setup_dof_timeseries_Hs2.375_Tp18.875_dir0"
DESIGNS = {
    "Strip theory": ROOT / "special course" / "VolturnUS-S_strip.yaml",
    "Potential flow": ROOT / "special course" / "VolturnUS-S_2ndorder_mooring_potentialflow.yaml",
}
HS_M = 2.375
TP_S = 18.875
HEADING_DEG = 0.0
GAMMA = 1.0
WIND_M_S = 17.1
DOFS = ("surge", "sway", "heave", "roll", "pitch", "yaw")
ORCA_COLUMNS = {
    "deflection": ("Dynamic x", "Dynamic y", "Dynamic z", "Dynamic Rx", "Dynamic Ry", "Dynamic Rz"),
    "velocity": ("x velocity", "y velocity", "z velocity", "x angular velocity", "y angular velocity", "z angular velocity"),
    "acceleration": ("x acceleration", "y acceleration", "z acceleration", "x angular acceleration", "y angular acceleration", "z angular acceleration"),
}


def read_orcaflex(path: Path) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.reader(stream))
    header_index = next(i for i, row in enumerate(rows) if row and row[0].strip() == "Time")
    names = [name.strip() for name in rows[header_index]]
    data = np.asarray([[float(value) for value in row] for row in rows[header_index + 1:] if row], dtype=float)
    wanted = set(sum(ORCA_COLUMNS.values(), ()))
    return data[:, names.index("Time")], {name: data[:, names.index(name)] for name in names if name in wanted}


def load_raft_results(design_path: Path):
    import yaml
    with design_path.open("r", encoding="utf-8") as stream:
        design = yaml.load(stream, Loader=yaml.FullLoader)
    design = copy.deepcopy(design)
    design["settings"]["max_freq"] = 0.15
    design["cases"] = {
        "keys": [*("wind_speed", "wind_heading", "turbulence", "turbine_status", "yaw_misalign", "wave_spectrum", "wave_period", "wave_height", "wave_heading", "wave_gamma")],
        "data": [[WIND_M_S, HEADING_DEG, 0.0, "parked", 0.0, "JONSWAP", TP_S, HS_M, HEADING_DEG, GAMMA]],
    }
    model = raft.Model(design)
    model.analyzeUnloaded()
    model.analyzeCases(display=0, progress=False)
    omega = np.asarray(model.results["freq_rad"], dtype=float).squeeze()
    if omega.ndim != 1:
        omega = omega.ravel()
    metrics = model.results["case_metrics"][0][0]
    raos = {}
    for index, dof in enumerate(DOFS):
        raos[dof] = np.asarray(metrics[f"{dof}_RA"])[0].squeeze()
        if raos[dof].ndim != 1:
            raos[dof] = raos[dof].ravel()
        if len(raos[dof]) != len(omega):
            raise ValueError(f"Unexpected RAO length for {dof}: {len(raos[dof])} vs {len(omega)}")
        if dof in ("roll", "pitch", "yaw"):
            raos[dof] = raos[dof] * np.pi / 180.0
    return omega, raos


def synthesize_time_histories(omega: np.ndarray, raos: dict[str, np.ndarray], time: np.ndarray, seed_count: int = 6):
    dw = float(np.median(np.diff(omega)))
    spectrum = np.asarray(JONSWAP(omega, HS_M, TP_S, Gamma=GAMMA), dtype=float)
    amplitudes = np.sqrt(np.maximum(2.0 * spectrum * dw, 0.0))
    output = {}
    for seed in range(1, seed_count + 1):
        rng = np.random.default_rng(seed)
        phases = rng.uniform(-np.pi, np.pi, len(omega))
        output[seed] = {}
        for dof, rao in raos.items():
            components = rao * amplitudes * np.exp(1j * phases)
            exponential = np.exp(1j * np.outer(time, omega))
            deflection_rad_or_m = (exponential @ components).real
            velocity = (exponential @ (1j * omega * components)).real
            acceleration = (exponential @ (-(omega ** 2) * components)).real
            if dof in ("roll", "pitch", "yaw"):
                deflection = np.rad2deg(deflection_rad_or_m)
                velocity = velocity
                acceleration = acceleration
            else:
                deflection = deflection_rad_or_m
            output[seed][dof] = {"deflection": deflection, "velocity": velocity, "acceleration": acceleration}
    return output


def orcaflex_seed_histories():
    histories = {}
    for path in sorted(CASE_DIR.glob("VolTurnUS_Dir0_Hs2.375m_Tp18.875s_*.csv")):
        seed = int(path.stem.rsplit("_", 1)[1])
        time, channels = read_orcaflex(path)
        histories[seed] = {"time": time, "channels": channels}
    return histories


def plot_family(kind: str, orca: dict, raft_models: dict[str, dict], time: np.ndarray, output: Path):
    if kind == "deflection":
        units = ("m", "m", "m", "deg", "deg", "deg")
        title_unit = "Deflection"
    elif kind == "velocity":
        units = ("m/s", "m/s", "m/s", "rad/s", "rad/s", "rad/s")
        title_unit = "Velocity"
    else:
        units = ("m/s²", "m/s²", "m/s²", "rad/s²", "rad/s²", "rad/s²")
        title_unit = "Acceleration"

    figure, axes = plt.subplots(3, 2, figsize=(14, 11), constrained_layout=True)
    for axis, dof, unit, index in zip(axes.flat, DOFS, units, range(6)):
        orca_values = np.asarray([
            seed_data["channels"][ORCA_COLUMNS[kind][index]]
            for seed_data in orca.values()
        ])
        orca_mean = np.mean(orca_values, axis=0)
        orca_sd = np.std(orca_values, axis=0, ddof=1) if len(orca_values) > 1 else np.zeros_like(orca_mean)
        axis.plot(time, orca_mean, color="black", lw=1.1, label="OrcaFlex mean")
        axis.fill_between(time, orca_mean - orca_sd, orca_mean + orca_sd, color="black", alpha=0.10, label="OrcaFlex seed SD")

        colors = {"Strip theory": "tab:orange", "Potential flow": "tab:blue"}
        for setup_name, seed_histories in raft_models.items():
            setup_values = np.asarray([hist[dof][kind] for hist in seed_histories.values()])
            setup_mean = np.mean(setup_values, axis=0)
            setup_sd = np.std(setup_values, axis=0, ddof=1) if len(setup_values) > 1 else np.zeros_like(setup_mean)
            axis.plot(time, setup_mean, color=colors[setup_name], lw=1.0, label=f"RAFT {setup_name}")
            axis.fill_between(time, setup_mean - setup_sd, setup_mean + setup_sd, color=colors[setup_name], alpha=0.08)

        axis.set_title(dof.capitalize())
        axis.set_ylabel(f"{title_unit} [{unit}]" )
        axis.set_xlabel("Time [s]")
        axis.grid(alpha=0.25)
        axis.set_axisbelow(True)
    axes.flat[0].legend(fontsize=8, ncols=2)
    figure.suptitle(
        f"Hs {HS_M:.3f} m | Tp {TP_S:.3f} s | Dir {HEADING_DEG:.0f} deg | gamma {GAMMA:g}\n"
        f"OrcaFlex mean of seeds 1–6; RAFT JONSWAP realizations use matching random seeds"
    )
    figure.savefig(output, dpi=180)
    plt.close(figure)


def write_metrics(path: Path, orca: dict, raft_models: dict[str, dict], kind: str, time: np.ndarray):
    rows = []
    orca_time = next(iter(orca.values()))["time"]
    for index, dof in enumerate(DOFS):
        for source, values in [("OrcaFlex", np.asarray([seed_data["channels"][ORCA_COLUMNS[kind][index]] for seed_data in orca.values()])),
                                *[(name, np.asarray([seed_histories[dof][kind] for seed_histories in model.values()])) for name, model in raft_models.items()]]:
            means = values
            rms = np.sqrt(np.mean(means ** 2, axis=1))
            std = np.std(means, axis=1)
            peak = np.max(np.abs(means), axis=1)
            rows.append({
                "quantity": kind,
                "dof": dof,
                "source": source,
                "mean_across_realizations": float(np.mean(means)),
                "rms_mean_across_realizations": float(np.mean(rms)),
                "std_mean_across_realizations": float(np.mean(std)),
                "peak_mean_across_realizations": float(np.mean(peak)),
                "realization_count": len(means),
            })
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    orca = orcaflex_seed_histories()
    orca_time = next(iter(orca.values()))["time"]

    raft_models = {}
    for setup_name, design_path in DESIGNS.items():
        omega, raos = load_raft_results(design_path)
        raft_models[setup_name] = synthesize_time_histories(omega, raos, orca_time)

    for kind in ("deflection", "velocity", "acceleration"):
        plot_family(kind, orca, raft_models, orca_time, OUTPUT_DIR / f"{kind}_comparison.png")
        write_metrics(OUTPUT_DIR / f"{kind}_metrics.csv", orca, raft_models, kind, orca_time)

    print(f"Wrote plots and metrics under {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
