"""Create special-course figures from previously exported CSV data.

This script only reads existing CSV files and never runs RAFT.
Generated files are grouped under ``results/special_course_full/data`` and
``results/special_course_full/plots``.

Run after SPECIAL_COURSE.py has completed:

    python examples/SPECIAL_COURSE_PLOT.py
"""
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = REPO_ROOT / "results" / "special_course_full"
DATA_DIR = OUTPUT_DIR / "data"
NATURAL_MODE_LABELS = ("Surge", "Sway", "Heave", "Roll", "Pitch", "Yaw")
NATURAL_FREQUENCY_COLORS = (
    "#1f77b4", "#ff7f0e", "#2ca02c",
    "#d62728", "#9467bd", "#8c564b",
)


def natural_frequency_label(index, frequency_hz):
    period = 1.0 / frequency_hz if frequency_hz > 0 else np.inf
    dof = NATURAL_MODE_LABELS[index] if index < 6 else "Mode"
    return f"f{index + 1} {dof}: {frequency_hz:.3f} Hz (T={period:.1f} s)"


def frequency_style(index):
    return {
        "color": NATURAL_FREQUENCY_COLORS[
            index % len(NATURAL_FREQUENCY_COLORS)
        ],
        "linestyle": "--",
        "linewidth": 1.1,
        "alpha": 0.55,
    }


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def read_natural_frequencies(path):
    return np.array([
        float(row["natural_frequency_hz"])
        for row in read_csv(path)
    ])


def plot_frequency_results(output_dir):
    data_dir = output_dir / "data"
    plot_dir = output_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    rows = read_csv(data_dir / "frequency_response.csv")
    summary = read_csv(data_dir / "case_summary.csv")
    frequencies = np.array(sorted({float(row["frequency_hz"]) for row in rows}))
    by_case = defaultdict(list)
    for row in rows:
        by_case[int(row["case_index"])].append(row)
    probabilities = {
        int(row["case_index"]): float(row["probability"]) for row in summary
    }
    natural_frequencies = read_natural_frequencies(
        data_dir / "natural_frequencies.csv"
    )

    psd_names = ("heave_PSD", "pitch_PSD", "surge_PSD", "yaw_PSD")
    psd_labels = (
        "Heave PSD (m^2/Hz)", "Pitch PSD (deg^2/Hz)",
        "Surge PSD (m^2/Hz)", "Yaw PSD (deg^2/Hz)",
    )
    common_cases = sorted(
        probabilities, key=probabilities.get, reverse=True
    )[:5]
    summary_values = {
        int(row["case_index"]): np.array([
            float(row[name]) for name in (
                "surge_std", "sway_std", "heave_std",
                "roll_std", "pitch_std", "yaw_std",
            )
        ])
        for row in summary
    }
    scale = np.maximum(
        np.max(np.array(list(summary_values.values())), axis=0), 1e-12
    )
    scores = {
        case: np.max(summary_values[case] / scale) for case in summary_values
    }
    critical_cases = sorted(scores, key=scores.get, reverse=True)[:5]
    summary_by_case = {
        int(row["case_index"]): row for row in summary
    }

    def case_legend_label(case):
        case_summary = summary_by_case[case]
        return (
            f"P={probabilities[case]:.1%}, "
            f"Hs={float(case_summary['wave_height_m']):.2f} m, "
            f"Tp={float(case_summary['wave_period_s']):.1f} s"
        )

    def plot_psds(cases, filename, title):
        fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True)
        for axis, name, label in zip(axes.flat, psd_names, psd_labels):
            for case in cases:
                case_rows = by_case[case]
                axis.plot(
                    frequencies,
                    [float(row[name]) for row in case_rows],
                    label=case_legend_label(case),
                )
            for index, frequency in enumerate(natural_frequencies):
                axis.axvline(
                    frequency,
                    **frequency_style(index),
                    label=natural_frequency_label(index, frequency),
                )
            axis.set_title(label.split(" (")[0])
            axis.set_ylabel(label.split(" (")[1].rstrip(")"))
            axis.grid(alpha=0.25)
            axis.legend(fontsize=7)
        for axis in axes[1]:
            axis.set_xlabel("Frequency (Hz)")
        fig.suptitle(title)
        fig.subplots_adjust(top=0.88, bottom=0.12, left=0.08, right=0.96)
        fig.savefig(plot_dir / filename, dpi=180)
        plt.close(fig)

    plot_psds(
        common_cases,
        "most_probable_psds.png",
        "Response PSDs for the five most probable ERA5 cases",
    )
    plot_psds(
        critical_cases,
        "highest_response_psds.png",
        "Response PSDs for the five most critical wave cases",
    )

    motion_metrics = (
        ("surge_std", "Platform surge", "m"),
        ("sway_std", "Platform sway", "m"),
        ("heave_std", "Platform heave", "m"),
        ("roll_std", "Platform roll", "deg"),
        ("pitch_std", "Platform pitch", "deg"),
        ("yaw_std", "Platform yaw", "deg"),
        ("nacelle_surge_rms", "Nacelle surge", "m"),
        ("nacelle_sway_rms", "Nacelle sway", "m"),
        ("nacelle_heave_rms", "Nacelle heave", "m"),
        ("nacelle_roll_rms", "Nacelle roll", "deg"),
        ("nacelle_pitch_rms", "Nacelle pitch", "deg"),
        ("nacelle_yaw_rms", "Nacelle yaw", "deg"),
    )
    acceleration_metrics = (
        ("nacelle_surge_accel_rms", "Nacelle surge acceleration", "m/s^2"),
        ("nacelle_sway_accel_rms", "Nacelle sway acceleration", "m/s^2"),
        ("nacelle_heave_accel_rms", "Nacelle heave acceleration", "m/s^2"),
        ("nacelle_roll_accel_rms", "Nacelle roll acceleration", "deg/s^2"),
        ("nacelle_pitch_accel_rms", "Nacelle pitch acceleration", "deg/s^2"),
        ("nacelle_yaw_accel_rms", "Nacelle yaw acceleration", "deg/s^2"),
    )

    def plot_rms_amplitudes(cases, filename, title, metrics):
        labels = [label for _, label, _ in metrics]
        units = [unit for _, _, unit in metrics]
        values = np.array([
            [float(summary_by_case[case][name]) for name, _, _ in metrics]
            for case in cases
        ])
        x = np.arange(len(metrics))
        width = 0.8 / len(cases)
        fig, axis = plt.subplots(figsize=(14, 7), constrained_layout=True)
        for rank, (case, row_values) in enumerate(zip(cases, values), start=1):
            axis.bar(
                x + (rank - 1.5) * width,
                row_values,
                width,
                label=case_legend_label(case),
            )
        axis.set(
            xlabel="Response channel",
            ylabel="RMS response amplitude",
            title=title,
            xticks=x,
            xticklabels=[f"{label}\n[{unit}]" for label, unit in zip(labels, units)],
        )
        axis.grid(axis="y", alpha=0.25)
        axis.legend(fontsize=8)
        axis.spines[["top", "right"]].set_visible(False)
        fig.savefig(plot_dir / filename, dpi=180)
        plt.close(fig)

    plot_rms_amplitudes(
        common_cases,
        "most_probable_motion_rms.png",
        "RMS motion amplitudes for the five most probable ERA5 cases",
        motion_metrics,
    )
    plot_rms_amplitudes(
        critical_cases,
        "highest_response_motion_rms.png",
        "RMS motion amplitudes for the five most critical wave cases",
        motion_metrics,
    )
    plot_rms_amplitudes(
        common_cases,
        "most_probable_acceleration_rms.png",
        "RMS acceleration amplitudes for the five most probable ERA5 cases",
        acceleration_metrics,
    )
    plot_rms_amplitudes(
        critical_cases,
        "highest_response_acceleration_rms.png",
        "RMS acceleration amplitudes for the five most critical wave cases",
        acceleration_metrics,
    )

    rao_names = (
        ("surge_rao", "Surge", "m/m"),
        ("sway_rao", "Sway", "m/m"),
        ("heave_rao", "Heave", "m/m"),
        ("roll_rao", "Roll", "rad/m"),
        ("pitch_rao", "Pitch", "rad/m"),
        ("yaw_rao", "Yaw", "rad/m"),
        ("nacelle_surge_rao", "Nacelle surge", "m/m"),
        ("nacelle_sway_rao", "Nacelle sway", "m/m"),
        ("nacelle_heave_rao", "Nacelle heave", "m/m"),
        ("nacelle_roll_rao", "Nacelle roll", "rad/m"),
        ("nacelle_pitch_rao", "Nacelle pitch", "rad/m"),
        ("nacelle_yaw_rao", "Nacelle yaw", "rad/m"),
        ("nacelle_surge_accel_rao", "Nacelle surge acceleration", "m/s^2/m"),
        ("nacelle_sway_accel_rao", "Nacelle sway acceleration", "m/s^2/m"),
        ("nacelle_heave_accel_rao", "Nacelle heave acceleration", "m/s^2/m"),
        ("nacelle_roll_accel_rao", "Nacelle roll acceleration", "rad/s^2/m"),
        ("nacelle_pitch_accel_rao", "Nacelle pitch acceleration", "rad/s^2/m"),
        ("nacelle_yaw_accel_rao", "Nacelle yaw acceleration", "rad/s^2/m"),
    )
    def plot_raos(cases, rao_dir, filename_suffix, title_suffix):
        rao_dir.mkdir(parents=True, exist_ok=True)
        for name, label, units in rao_names:
            fig, axis = plt.subplots(figsize=(8, 5), constrained_layout=True)
            for case in cases:
                axis.plot(
                    frequencies,
                    [float(row[name]) for row in by_case[case]],
                    label=case_legend_label(case),
                )
            for index, frequency in enumerate(natural_frequencies):
                axis.axvline(
                    frequency,
                    **frequency_style(index),
                    label=natural_frequency_label(index, frequency),
                )
            axis.set(
                xlabel="Frequency [Hz]",
                ylabel=f"RAO [{units}]",
                title=f"{label} RAO ({title_suffix} cases)",
            )
            axis.grid(alpha=0.25)
            axis.legend(fontsize=8)
            axis.spines[["top", "right"]].set_visible(False)
            fig.savefig(
                rao_dir / f"{name}_{filename_suffix}.png",
                dpi=180,
            )
            plt.close(fig)

    plot_raos(
        common_cases, plot_dir / "raos" / "common_cases",
        "common_cases", "most probable",
    )
    plot_raos(
        critical_cases, plot_dir / "raos" / "critical_cases",
        "critical_cases",
        "highest response",
    )


def plot_sensitivity(
        output_dir, input_folder="common_cases",
        plot_folder="common_cases", case_group="Most probable"):
    rows = read_csv(
        output_dir / "data" / "wave_heading_sensitivity" / input_folder
        / "response_by_heading.csv"
    )
    headings = sorted({float(row["wave_heading_deg"]) for row in rows})
    metrics = (
        ("surge_std", "Surge RMS (m)"),
        ("sway_std", "Sway RMS (m)"),
        ("heave_std", "Heave RMS (m)"),
        ("roll_std", "Roll RMS (deg)"),
        ("pitch_std", "Pitch RMS (deg)"),
        ("yaw_std", "Yaw RMS (deg)"),
        ("AxRNA_std", "Nacelle longitudinal acceleration RMS (m/s^2)"),
        ("nacelle_surge_rms", "Nacelle surge RMS (m)"),
        ("nacelle_sway_rms", "Nacelle sway RMS (m)"),
        ("nacelle_heave_rms", "Nacelle heave RMS (m)"),
        ("nacelle_roll_rms", "Nacelle roll RMS (deg)"),
        ("nacelle_pitch_rms", "Nacelle pitch RMS (deg)"),
        ("nacelle_yaw_rms", "Nacelle yaw RMS (deg)"),
        ("nacelle_surge_accel_rms", "Nacelle surge acceleration RMS (m/s^2)"),
        ("nacelle_sway_accel_rms", "Nacelle sway acceleration RMS (m/s^2)"),
        ("nacelle_heave_accel_rms", "Nacelle heave acceleration RMS (m/s^2)"),
        ("nacelle_roll_accel_rms", "Nacelle roll acceleration RMS (deg/s^2)"),
        ("nacelle_pitch_accel_rms", "Nacelle pitch acceleration RMS (deg/s^2)"),
        ("nacelle_yaw_accel_rms", "Nacelle yaw acceleration RMS (deg/s^2)"),
    )
    plot_dir = (
        output_dir / "plots" / "wave_heading_sensitivity" / plot_folder
    )
    plot_dir.mkdir(parents=True, exist_ok=True)
    for metric, label in metrics:
        fig, axis = plt.subplots(figsize=(8, 5), constrained_layout=True)
        labels = sorted({row["selection_label"] for row in rows})
        for selection_label in labels:
            selected = [
                row for row in rows
                if row["selection_label"] == selection_label
            ]
            selected.sort(key=lambda row: float(row["wave_heading_deg"]))
            case = selected[0]
            axis.plot(
                headings,
                [float(row[metric]) for row in selected],
                "o-",
                label=(
                    f"{selection_label}: "
                    f"Hs={float(case['wave_height_m']):.2f} m, "
                    f"Tp={float(case['wave_period_s']):.1f} s, "
                    f"P={float(case['probability']):.1%}"
                ),
            )
        axis.set(
            xlabel="Wave heading (deg)",
            ylabel=label,
            title=f"{label} versus wave heading ({case_group})",
            xticks=headings,
        )
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8)
        axis.spines[["top", "right"]].set_visible(False)
        filename = metric.replace("_std", "") + "_wave_heading.png"
        fig.savefig(plot_dir / filename, dpi=180)
        plt.close(fig)


def main():
    required = (
        DATA_DIR / "frequency_response.csv",
        DATA_DIR / "case_summary.csv",
        DATA_DIR / "natural_frequencies.csv",
    )
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Run SPECIAL_COURSE.py first; missing: " + ", ".join(missing)
        )
    plot_frequency_results(OUTPUT_DIR)
    sensitivity_csv = (
        DATA_DIR / "wave_heading_sensitivity" / "common_cases"
        / "response_by_heading.csv"
    )
    if sensitivity_csv.exists():
        plot_sensitivity(OUTPUT_DIR)
    critical_sensitivity_csv = (
        DATA_DIR / "wave_heading_sensitivity" / "critical_cases"
        / "response_by_heading.csv"
    )
    if critical_sensitivity_csv.exists():
            plot_sensitivity(
            OUTPUT_DIR,
            input_folder="critical_cases",
            plot_folder="critical_cases",
            case_group="Highest response",
        )
    else:
        print(
            "Critical sensitivity data not found. To calculate it separately, "
            "run examples/SPECIAL_COURSE_CRITICAL_SENSITIVITY.py."
        )
    print(f"Saved plots to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
