"""Compare PM and JONSWAP spectral assumptions for representative ERA5 states.

Run from the repository root with ``python examples/spectrum_sensitivity.py``.
The RAFT response comparison uses the VolturnUS-S design and holds wind and
wave heading fixed so that only spectral shape changes.
"""

from __future__ import annotations

import csv
import copy
from pathlib import Path
import sys

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from raft.helpers import JONSWAP

try:
    from SPECIAL_COURSE import KEYS_DEFAULT, load_design, run
except ModuleNotFoundError:
    from examples.SPECIAL_COURSE import (
        KEYS_DEFAULT, load_design, run,
    )


STATES_FILE = (
    REPO_ROOT / "Pre_Processing" / "wave_results_2006_2025"
    / "jonswap_constructed_states.csv"
)
OUTPUT_DIR = REPO_ROOT / "results" / "spectrum_sensitivity"
ERA5_CACHE = (
    REPO_ROOT / "Pre_Processing" / "era5_processed"
    / "era5_point_2006_2025.parquet"
)
GAMMAS = (1.0, 3.3, 5.0)
FREQUENCY_HZ = np.geomspace(0.001, 10.0, 20000)


def load_states(path: Path = STATES_FILE) -> list[dict[str, float]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    required = {"state_id", "hs_m", "tp_s"}
    if not rows or not required <= set(rows[0]):
        raise ValueError(f"{path} must contain {sorted(required)}")
    return [
        {
            "state_id": row["state_id"],
            "hs_m": float(row["hs_m"]),
            "tp_s": float(row["tp_s"]),
        }
        for row in rows
    ]


def spectrum_diagnostics(hs: float, tp: float, gamma: float) -> dict[str, float]:
    density = np.asarray(
        JONSWAP(2.0 * np.pi * FREQUENCY_HZ, hs, tp, Gamma=gamma),
        dtype=float,
    ) * (2.0 * np.pi)
    moments = [
        float(np.trapezoid(FREQUENCY_HZ**order * density, FREQUENCY_HZ))
        for order in range(3)
    ]
    peak_index = int(np.argmax(density))
    return {
        "hs_reconstructed_m": 4.0 * np.sqrt(moments[0]),
        "tp_reconstructed_s": 1.0 / FREQUENCY_HZ[peak_index],
        "tz_s": np.sqrt(moments[0] / moments[2]),
        "m0_m2": moments[0],
        "peak_frequency_hz": FREQUENCY_HZ[peak_index],
    }


def build_cases(states: list[dict[str, float]]) -> list[list[object]]:
    cases = []
    for state in states:
        for gamma in GAMMAS:
            cases.append([
                10.0, 0.0, 0.0, "parked", 0.0, "JONSWAP",
                state["tp_s"], state["hs_m"], 0.0, gamma,
            ])
    return cases


def run_sensitivity(
    design: dict, states: list[dict[str, float]]
) -> tuple[list[dict[str, object]], list[dict[str, float]]]:
    cases = build_cases(states)
    sensitivity_design = copy.deepcopy(design)
    sensitivity_design["cases"] = {
        "keys": [*KEYS_DEFAULT, "wave_gamma"],
        "data": cases,
    }
    model = run(sensitivity_design, display=0)
    response_rows = []
    spectral_rows = []
    for index, (state, gamma) in enumerate(
        (state, gamma) for state in states for gamma in GAMMAS
    ):
        metrics = model.results["case_metrics"][index][0]
        response_rows.append({
            "state_id": state["state_id"],
            "gamma": gamma,
            "hs_m": state["hs_m"],
            "tp_s": state["tp_s"],
            "surge_std_m": float(np.asarray(metrics["surge_std"]).squeeze()),
            "heave_std_m": float(np.asarray(metrics["heave_std"]).squeeze()),
            "pitch_std_deg": float(np.asarray(metrics["pitch_std"]).squeeze()),
            "AxRNA_std_m_s2": float(np.asarray(metrics["AxRNA_std"]).squeeze()),
        })
        spectral_rows.append({
            "state_id": state["state_id"],
            "gamma": gamma,
            **spectrum_diagnostics(state["hs_m"], state["tp_s"], gamma),
        })
    return response_rows, spectral_rows


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise ValueError("Cannot write an empty result table")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_spectral_checks(rows: list[dict[str, object]], path: Path) -> None:
    state_order = [state["state_id"] for state in load_states()]
    labels = {
        "most_probable": "Most probable",
        "hs_p50": "Hs P50",
        "hs_p90": "Hs P90",
        "hs_p99": "Hs P99",
    }
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for gamma in GAMMAS:
        selected = [
            row for row in rows
            if float(row["gamma"]) == gamma
        ]
        selected.sort(key=lambda row: state_order.index(row["state_id"]))
        x = np.arange(len(selected))
        axes[0].plot(
            x, [row["tz_s"] for row in selected], "o-",
            label=fr"$\gamma={gamma:g}$",
        )
        axes[1].plot(
            x, [row["tp_reconstructed_s"] for row in selected], "o-",
            label=fr"$\gamma={gamma:g}$",
        )
    axes[0].set_ylabel("$T_z$ [s]")
    axes[0].set_title("Spectral bandwidth check")
    axes[1].set_ylabel("Reconstructed $T_p$ [s]")
    axes[1].set_title("Peak-period check")
    for axis in axes:
        axis.set_xticks(range(len(state_order)))
        axis.set_xticklabels([labels[state] for state in state_order],
                             rotation=20, ha="right")
        axis.grid(True, alpha=0.3)
        axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def plot_response_comparison(rows: list[dict[str, object]], path: Path) -> None:
    state_order = [state["state_id"] for state in load_states()]
    labels = {
        "most_probable": "Most probable",
        "hs_p50": "Hs P50",
        "hs_p90": "Hs P90",
        "hs_p99": "Hs P99",
    }
    metrics = (
        ("surge_std_m", "Surge RMS [m]"),
        ("heave_std_m", "Heave RMS [m]"),
        ("pitch_std_deg", "Pitch RMS [deg]"),
        ("AxRNA_std_m_s2", "Nacelle acceleration RMS [m/s²]"),
    )
    figure, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True)
    for axis, (metric, ylabel) in zip(axes.flat, metrics):
        for gamma in GAMMAS:
            selected = [
                row for row in rows
                if float(row["gamma"]) == gamma
            ]
            selected.sort(key=lambda row: state_order.index(row["state_id"]))
            axis.plot(
                range(len(selected)),
                [float(row[metric]) for row in selected],
                "o-",
                label=fr"$\gamma={gamma:g}$",
            )
        axis.set_ylabel(ylabel)
        axis.grid(True, alpha=0.3)
        axis.set_xticks(range(len(state_order)))
        axis.set_xticklabels([labels[state] for state in state_order],
                             rotation=20, ha="right")
    axes[0, 0].set_title("RAFT response sensitivity to spectral shape")
    axes[0, 0].legend()
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def compare_bulk_data(
    states: list[dict[str, float]], spectral_rows: list[dict[str, object]],
    cache_path: Path = ERA5_CACHE,
) -> list[dict[str, object]]:
    data = pd.read_parquet(cache_path)
    required = {"swh", "pp1d", "wsp", "mp2"}
    if not required <= set(data.columns):
        raise ValueError(f"{cache_path} must contain {sorted(required)}")
    valid = data.dropna(subset=["swh", "pp1d"]).copy()
    rows = []
    for state in states:
        distance = (
            ((valid["swh"] - state["hs_m"]) / max(state["hs_m"], 0.25)) ** 2
            + ((valid["pp1d"] - state["tp_s"]) / max(state["tp_s"], 0.25)) ** 2
        )
        selected = valid.loc[distance.nsmallest(100).index]
        model_rows = [
            row for row in spectral_rows
            if row["state_id"] == state["state_id"]
        ]
        for model in model_rows:
            rows.append({
                "state_id": state["state_id"],
                "gamma": model["gamma"],
                "target_hs_m": state["hs_m"],
                "target_tp_s": state["tp_s"],
                "model_tz_s": model["tz_s"],
                "actual_sample_count": len(selected),
                "actual_wsp_mean": selected["wsp"].mean(),
                        "actual_wsp_mean": selected["wsp"].mean(),
                        "actual_wsp_median": selected["wsp"].median(),
                "actual_mp2_count": selected["mp2"].notna().sum(),
                "actual_mp2_mean_s": selected["mp2"].mean(),
                "actual_mp2_median_s": selected["mp2"].median(),
            })
    return rows


def plot_bulk_comparison(rows: list[dict[str, object]], path: Path) -> None:
    state_order = [state["state_id"] for state in load_states()]
    labels = {
        "most_probable": "Most probable",
        "hs_p50": "Hs P50",
        "hs_p90": "Hs P90",
        "hs_p99": "Hs P99",
    }
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for gamma in GAMMAS:
        selected = [
            row for row in rows if float(row["gamma"]) == gamma
        ]
        selected.sort(key=lambda row: state_order.index(row["state_id"]))
        x = np.arange(len(selected))
        axes[0].plot(
            x, [float(row["model_tz_s"]) for row in selected], "o-",
            label=fr"Model $\gamma={gamma:g}$",
        )
    actual = [
        next(row for row in rows if row["state_id"] == state)
        for state in state_order
    ]
    axes[0].plot(
        range(len(actual)),
        [float(row["actual_mp2_mean_s"]) for row in actual],
        "ks--", label="ERA5",
    )
    axes[0].set_ylabel("$T_z$ / ERA5 `mp2` [s]")
    axes[0].set_title("Model bandwidth versus ERA5 bulk period")
    axes[1].plot(
        range(len(actual)),
        [float(row["actual_wsp_mean"]) for row in actual],
        "ko-", label="ERA5",
    )
    axes[1].axhline(
        4.138785869830987, color="tab:gray", linestyle=":",
        label="2006–2025 overall mean",
    )
    axes[1].set_ylabel("ERA5 spectral peakedness `wsp` mean")
    axes[1].set_title("ERA5 peakedness by representative state")
    for axis in axes:
        axis.set_xticks(range(len(state_order)))
        axis.set_xticklabels([labels[state] for state in state_order],
                             rotation=20, ha="right")
        axis.grid(True, alpha=0.3)
        axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def main() -> None:
    states = load_states()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    response_rows, spectral_rows = run_sensitivity(load_design(), states)
    write_csv(OUTPUT_DIR / "response_comparison.csv", response_rows)
    write_csv(OUTPUT_DIR / "spectral_checks.csv", spectral_rows)
    plot_spectral_checks(
        spectral_rows, OUTPUT_DIR / "spectral_checks.png"
    )
    plot_response_comparison(
        response_rows, OUTPUT_DIR / "response_comparison.png"
    )
    bulk_rows = compare_bulk_data(states, spectral_rows)
    write_csv(OUTPUT_DIR / "bulk_data_comparison.csv", bulk_rows)
    plot_bulk_comparison(
        bulk_rows, OUTPUT_DIR / "bulk_data_comparison.png"
    )
    print(f"Saved {OUTPUT_DIR / 'response_comparison.csv'}")
    print(f"Saved {OUTPUT_DIR / 'spectral_checks.csv'}")
    print(f"Saved {OUTPUT_DIR / 'spectral_checks.png'}")
    print(f"Saved {OUTPUT_DIR / 'response_comparison.png'}")
    print(f"Saved {OUTPUT_DIR / 'bulk_data_comparison.csv'}")
    print(f"Saved {OUTPUT_DIR / 'bulk_data_comparison.png'}")


if __name__ == "__main__":
    main()
