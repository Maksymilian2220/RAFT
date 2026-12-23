"""Compare RAOs, response PSDs, and motion standard deviations.

The comparison uses two RAFT models with the same JONSWAP sea state:

- Strip-theory hydrodynamics
- Potential-flow hydrodynamics with second-order wave forces

Run from the RAFT repository root:

    python "special course/comparison_wave_hydrodynamics.py"
"""

import argparse
import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import yaml


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(REPO_ROOT))

# MoorPy versions that use numpy.trapezoid are incompatible with NumPy 1.x.
# RAFT may run in environments where only numpy.trapz is available.
if not hasattr(np, "trapezoid") and hasattr(np, "trapz"):
    np.trapezoid = np.trapz

import raft


# Selected JONSWAP sea state. Change these values to compare another case.
HS = 7.0          # Significant wave height [m]
TP = 16.0         # Peak period [s]
WAVE_HEADING = 0.0
GAMMA = 1
WIND_SPEED = 0.0
TURBULENCE = 0.0

DESIGN_FILES = {
    "strip": SCRIPT_DIR / "VolturnUS-S_strip.yaml",
    "potential": SCRIPT_DIR / "VolturnUS-S_2ndorder_mooring_potentialflow.yaml",
}

OUTPUT_DIR = SCRIPT_DIR / "results" / "comparison_wave_hydrodynamics"
MIN_FREQ = 0.001
MAX_FREQ = 0.30

DOFS = ("surge", "sway", "heave", "roll", "pitch", "yaw")
CASE_KEYS = [
    "wind_speed",
    "wind_heading",
    "turbulence",
    "turbine_status",
    "yaw_misalign",
    "wave_spectrum",
    "wave_period",
    "wave_height",
    "wave_heading",
    "wave_gamma",
]


def load_design(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        design = yaml.load(handle, Loader=yaml.FullLoader)
    if not isinstance(design, dict):
        raise ValueError(f"{path} does not contain a YAML mapping.")
    return design


def run_model(
    design_path: Path,
    *,
    hs: float,
    tp: float,
    heading: float,
    gamma: float,
    wind_speed: float,
    turbulence: float,
) -> raft.Model:
    design = load_design(design_path)
    design.setdefault("settings", {})
    design["settings"]["min_freq"] = MIN_FREQ
    design["settings"]["max_freq"] = MAX_FREQ
    design["cases"] = {
        "keys": CASE_KEYS,
        "data": [[
            wind_speed,
            heading,
            turbulence,
            "parked",
            0.0,
            "JONSWAP",
            tp,
            hs,
            heading,
            gamma,
        ]],
    }

    model = raft.Model(design)
    model.analyzeUnloaded()
    model.analyzeCases(display=0)
    return model


def displacement_raos(model: raft.Model) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    frequencies_rad = np.asarray(model.results["freq_rad"], dtype=float)
    frequencies_hz = frequencies_rad / (2.0 * np.pi)
    fowt = model.fowtList[0]
    metrics = model.results["case_metrics"][0][0]
    wave_amplitude = np.asarray(fowt.zeta[0, :], dtype=complex)

    raos = {}
    for dof in DOFS:
        response = np.asarray(metrics[f"{dof}_RA"])[0, :].astype(complex)
        if dof in ("roll", "pitch", "yaw"):
            response *= np.pi / 180.0
        rao = np.zeros_like(response)
        nonzero = np.abs(wave_amplitude) > 0.0
        rao[nonzero] = response[nonzero] / wave_amplitude[nonzero]
        raos[dof] = np.abs(rao)
    return frequencies_hz, raos


def response_psds(model: raft.Model) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    frequencies_rad = np.asarray(model.results["freq_rad"], dtype=float)
    frequencies_hz = frequencies_rad / (2.0 * np.pi)
    metrics = model.results["case_metrics"][0][0]

    psds = {
        dof: np.squeeze(np.asarray(metrics[f"{dof}_PSD"], dtype=float)).astype(float)
        for dof in DOFS
    }
    return frequencies_hz, psds


def standard_deviations(model: raft.Model) -> dict[str, float]:
    metrics = model.results["case_metrics"][0][0]
    return {
        dof: float(np.asarray(metrics[f"{dof}_std"]).squeeze())
        for dof in DOFS
    }


def relative_difference(reference: np.ndarray, compared: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(
            np.abs(reference) > 1e-12,
            100.0 * (compared - reference) / np.abs(reference),
            np.nan,
        )


def save_comparison_csv(
    frequencies_hz: np.ndarray,
    strip_raos: dict[str, np.ndarray],
    potential_raos: dict[str, np.ndarray],
    strip_psds: dict[str, np.ndarray],
    potential_psds: dict[str, np.ndarray],
    strip_std: dict[str, float],
    potential_std: dict[str, float],
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    with (output_dir / "rao_comparison.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "frequency_hz",
            "dof",
            "unit",
            "strip_theory",
            "potential_flow",
            "difference_potential_minus_strip",
            "relative_difference_percent",
        ])
        for dof in DOFS:
            unit = "rad/m" if dof in ("roll", "pitch", "yaw") else "m/m"
            strip_values = strip_raos[dof]
            potential_values = potential_raos[dof]
            differences = relative_difference(strip_values, potential_values)
            for frequency_hz, strip_value, potential_value, difference in zip(
                frequencies_hz,
                strip_values,
                potential_values,
                differences,
            ):
                writer.writerow([
                    frequency_hz,
                    dof,
                    unit,
                    strip_value,
                    potential_value,
                    potential_value - strip_value,
                    difference,
                ])

    with (output_dir / "psd_comparison.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "frequency_hz",
            "dof",
            "unit",
            "strip_theory",
            "potential_flow",
            "difference_potential_minus_strip",
            "relative_difference_percent",
        ])
        for dof in DOFS:
            unit = (
                "deg^2/Hz" if dof in ("roll", "pitch", "yaw")
                else "m^2/Hz"
            )
            strip_values = strip_psds[dof]
            potential_values = potential_psds[dof]
            differences = relative_difference(strip_values, potential_values)
            for frequency_hz, strip_value, potential_value, difference in zip(
                frequencies_hz,
                strip_values,
                potential_values,
                differences,
            ):
                writer.writerow([
                    frequency_hz,
                    dof,
                    unit,
                    strip_value,
                    potential_value,
                    potential_value - strip_value,
                    difference,
                ])

    with (output_dir / "std_comparison.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "dof",
            "unit",
            "strip_theory",
            "potential_flow",
            "difference_potential_minus_strip",
            "relative_difference_percent",
        ])
        for dof in DOFS:
            unit = "deg" if dof in ("roll", "pitch", "yaw") else "m"
            strip_value = strip_std[dof]
            potential_value = potential_std[dof]
            difference = relative_difference(
                np.array([strip_value]),
                np.array([potential_value]),
            )[0]
            writer.writerow([
                dof,
                unit,
                strip_value,
                potential_value,
                potential_value - strip_value,
                difference,
            ])


def plot_comparison(
    frequencies_hz: np.ndarray,
    strip_raos: dict[str, np.ndarray],
    potential_raos: dict[str, np.ndarray],
    strip_psds: dict[str, np.ndarray],
    potential_psds: dict[str, np.ndarray],
    strip_std: dict[str, float],
    potential_std: dict[str, float],
    output_dir: Path,
) -> None:
    def save_subplot_grid(
        data_a: dict[str, np.ndarray],
        data_b: dict[str, np.ndarray],
        filename: str,
        ylabel_prefix: str,
        title: str,
    ) -> None:
        figure, axes = plt.subplots(3, 2, figsize=(12, 10), sharex=True)
        for dof, axis in zip(DOFS, axes.flat):
            if dof in ("roll", "pitch", "yaw"):
                unit = "deg" if ylabel_prefix == "Response PSD" else "rad/m"
            else:
                unit = "m" if ylabel_prefix == "Response PSD" else "m/m"
            axis.plot(
                frequencies_hz,
                data_a[dof],
                label="Strip theory",
                linewidth=1.8,
            )
            axis.plot(
                frequencies_hz,
                data_b[dof],
                label="Potential flow + 2nd order",
                linewidth=1.8,
            )
            axis.set_title(dof.capitalize())
            axis.grid(True, alpha=0.25)
            if ylabel_prefix == "Response PSD":
                axis.set_ylabel(f"PSD [{unit}²/Hz]")
            else:
                axis.set_ylabel(f"RAO [{unit}]")
        for axis in axes[-1, :]:
            axis.set_xlabel("Frequency [Hz]")
        axes.flat[0].legend(loc="best")
        figure.suptitle(title)
        figure.tight_layout()
        figure.savefig(output_dir / filename, dpi=200)
        plt.close(figure)

    save_subplot_grid(
        strip_raos,
        potential_raos,
        "rao_comparison.png",
        "Displacement RAO",
        "Displacement RAO Comparison",
    )
    save_subplot_grid(
        strip_psds,
        potential_psds,
        "psd_comparison.png",
        "Response PSD",
        "Response PSD Comparison",
    )

    positions = np.arange(len(DOFS))
    strip_values = [strip_std[dof] for dof in DOFS]
    potential_values = [potential_std[dof] for dof in DOFS]
    figure, axis = plt.subplots(figsize=(10, 6), constrained_layout=True)
    width = 0.38
    axis.bar(
        positions - width / 2,
        strip_values,
        width,
        label="Strip theory",
    )
    axis.bar(
        positions + width / 2,
        potential_values,
        width,
        label="Potential flow + 2nd order",
    )
    axis.set_xticks(positions, [dof.capitalize() for dof in DOFS])
    axis.set_ylabel("Standard deviation [m for translations, deg for rotations]")
    axis.set_title("Motion Standard Deviation Comparison")
    axis.grid(True, axis="y", alpha=0.25)
    axis.legend()
    figure.savefig(output_dir / "std_comparison.png", dpi=200)
    plt.close(figure)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare strip and potential-flow RAFT results."
    )
    parser.add_argument("--hs", type=float, default=HS)
    parser.add_argument("--tp", type=float, default=TP)
    parser.add_argument("--heading", type=float, default=WAVE_HEADING)
    parser.add_argument("--gamma", type=float, default=GAMMA)
    parser.add_argument("--wind-speed", type=float, default=WIND_SPEED)
    parser.add_argument("--turbulence", type=float, default=TURBULENCE)
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.hs < 0.0:
        raise ValueError("--hs must be non-negative.")
    if args.tp <= 0.0:
        raise ValueError("--tp must be positive.")

    print(
        f"Running Hs={args.hs:g} m, Tp={args.tp:g} s, "
        f"heading={args.heading:g} deg, gamma={args.gamma:g}"
    )

    models = {
        label: run_model(
            design_path,
            hs=args.hs,
            tp=args.tp,
            heading=args.heading,
            gamma=args.gamma,
            wind_speed=args.wind_speed,
            turbulence=args.turbulence,
        )
        for label, design_path in DESIGN_FILES.items()
    }

    strip_frequencies, strip_raos = displacement_raos(models["strip"])
    potential_frequencies, potential_raos = displacement_raos(models["potential"])
    if not np.allclose(strip_frequencies, potential_frequencies):
        raise ValueError("The two models returned different RAFT frequency grids.")

    _, strip_psds = response_psds(models["strip"])
    _, potential_psds = response_psds(models["potential"])
    strip_std = standard_deviations(models["strip"])
    potential_std = standard_deviations(models["potential"])

    output_dir = args.output
    save_comparison_csv(
        strip_frequencies,
        strip_raos,
        potential_raos,
        strip_psds,
        potential_psds,
        strip_std,
        potential_std,
        output_dir,
    )
    plot_comparison(
        strip_frequencies,
        strip_raos,
        potential_raos,
        strip_psds,
        potential_psds,
        strip_std,
        potential_std,
        output_dir,
    )

    print("\nStandard deviation comparison:")
    for dof in DOFS:
        unit = "deg" if dof in ("roll", "pitch", "yaw") else "m"
        strip_value = strip_std[dof]
        potential_value = potential_std[dof]
        percent = (
            100.0 * (potential_value - strip_value) / abs(strip_value)
            if abs(strip_value) > 1e-12
            else float("nan")
        )
        print(
            f"{dof:>5}: strip={strip_value:.6g} {unit}, "
            f"potential={potential_value:.6g} {unit}, "
            f"difference={percent:.3f}%"
        )

    print(f"\nSaved comparison files to {output_dir}")


if __name__ == "__main__":
    main()