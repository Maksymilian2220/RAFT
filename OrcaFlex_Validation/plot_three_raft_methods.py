"""Compare the three saved RAFT method CSV files with grouped bar plots."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import welch


SCRIPT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = SCRIPT_DIR / "plots" / "three_method_comparison"
PLOT_STRIP_THEORY = True
PLOT_POTENTIAL_THEORY = False
PLOT_POTENTIAL_STRIP = True
PLOT_ORCAFLEX = True

METHOD_FILES = {
    "Strip theory": SCRIPT_DIR / "raft_results_Striptheory.csv",
    "Potential theory": SCRIPT_DIR / "raft_results_PotentialTheory.csv",
    "Potential + strip": SCRIPT_DIR / "raft_results_PotentialStrip_combined.csv",
}
TRANSLATIONAL_DOFS = ("surge", "sway", "heave")
ROTATIONAL_DOFS = ("roll", "pitch", "yaw")
RESPONSES = ("position", "velocity", "acceleration")
COLORS = {
    "Strip theory": "#4C78A8",
    "Potential theory": "#F58518",
    "Potential + strip": "#54A24B",
    "OrcaFlex": "#9D3C3C",
}


ORCAFLEX_DIR = (
    SCRIPT_DIR / "JONSWAP_gamma1_Dir0_Hs1.625m_Tp12.125s"
)
ORCAFLEX_PLATFORM = ORCAFLEX_DIR / "IEA15MW_Dir0_Hs1.625m_Tp12.125s_1.csv"
ORCAFLEX_NACELLE = ORCAFLEX_DIR / "Nacelle_Dir0_Hs1.625m_Tp12.125s_1.csv"

ORCAFLEX_CHANNELS = {
    "platform": {
        "position": {
            "surge": ("Dynamic x", 1.0),
            "sway": ("Dynamic y", 1.0),
            "heave": ("Dynamic z", 1.0),
            "roll": ("Dynamic Rx", 1.0),
            "pitch": ("Dynamic Ry", 1.0),
            "yaw": ("Dynamic Rz", 1.0),
        },
        "velocity": {
            "surge": ("GX velocity", 1.0),
            "sway": ("GY velocity", 1.0),
            "heave": ("GZ velocity", 1.0),
            "roll": ("x angular velocity", 180.0 / np.pi),
            "pitch": ("y angular velocity", 180.0 / np.pi),
            "yaw": ("z angular velocity", 180.0 / np.pi),
        },
        "acceleration": {
            "surge": ("GX acceleration", 1.0),
            "sway": ("GY acceleration", 1.0),
            "heave": ("GZ acceleration", 1.0),
            "roll": ("x angular acceleration", 180.0 / np.pi),
            "pitch": ("y angular acceleration", 180.0 / np.pi),
            "yaw": ("z angular acceleration", 180.0 / np.pi),
        },
    },
    "nacelle": {
        "position": {
            "surge": ("Dynamic x", 1.0),
            "sway": ("Dynamic y", 1.0),
            "heave": ("Dynamic z", 1.0),
            "roll": ("Dynamic Rx", 1.0),
            "pitch": ("Dynamic Ry", 1.0),
            "yaw": ("Dynamic Rz", 1.0),
        },
        "velocity": {
            "surge": ("GX velocity", 1.0),
            "sway": ("GY velocity", 1.0),
            "heave": ("GZ velocity", 1.0),
            "roll": ("x angular velocity", 180.0 / np.pi),
            "pitch": ("y angular velocity", 180.0 / np.pi),
            "yaw": ("z angular velocity", 180.0 / np.pi),
        },
        "acceleration": {
            "surge": ("GX acceleration", 1.0),
            "sway": ("GY acceleration", 1.0),
            "heave": ("GZ acceleration", 1.0),
            "roll": ("x angular acceleration", 180.0 / np.pi),
            "pitch": ("y angular acceleration", 180.0 / np.pi),
            "yaw": ("z angular acceleration", 180.0 / np.pi),
        },
    },
}


def read_csv(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing RAFT results: {path}")
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def read_orcaflex(path: Path) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing OrcaFlex export: {path}")

    text = path.read_text(encoding="utf-8-sig", errors="replace")
    rows = list(csv.reader(text.splitlines()))
    header_rows = [
        index for index, row in enumerate(rows)
        if row and row[0].strip() == "Time"
    ]
    if len(header_rows) != 1:
        raise ValueError(
            f"Expected one numeric Time header in {path}, got {len(header_rows)}"
        )

    header_index = header_rows[0]
    header = [name.strip() for name in rows[header_index]]
    data = np.asarray([
        [float(value) for value in row]
        for row in rows[header_index + 1:]
        if row and len(row) == len(header)
    ], dtype=float)
    if data.ndim != 2:
        raise ValueError(f"Could not parse numeric data in {path}")

    time = data[:, header.index("Time")]
    channels = {
        name: data[:, index]
        for index, name in enumerate(header)
    }
    return time, channels


def result_value(rows: list[dict], location: str, dof: str,
                 response: str) -> tuple[float, str]:
    matches = [
        row for row in rows
        if row["location"] == location
        and row["dof"] == dof
        and row["response"] == response
    ]
    if len(matches) != 1:
        raise ValueError(
            f"Expected one {location}/{dof}/{response} result, got {len(matches)}"
        )
    return float(matches[0]["standard_deviation"]), matches[0]["unit"]


def plot_platform_rotation_statistics(
    method_rows: dict, orcaflex_data: dict
) -> None:
    statistics = {}
    for method, rows in method_rows.items():
        selected = {
            row["dof"]: row for row in rows
            if row["location"] == "platform" and row["response"] == "position"
            and row["dof"] in ROTATIONAL_DOFS
        }
        if any(dof not in selected or not selected[dof].get("mean", "")
               for dof in ROTATIONAL_DOFS):
            print(f"Mean rotations unavailable for {method}; "
                  "rerun run_Raft.py.")
            continue
        means = np.array([
            float(selected[dof]["mean"]) for dof in ROTATIONAL_DOFS
        ])
        deviations = np.array([
            float(selected[dof]["standard_deviation"])
            for dof in ROTATIONAL_DOFS
        ])
        statistics[method] = (means, np.hypot(means, deviations))

    if orcaflex_data:
        channels = orcaflex_data["platform"][1]
        angles = np.array([
            np.rad2deg(np.unwrap(np.deg2rad(channels[f"Rotation {index}"])))
            for index in (1, 2, 3)
        ])
        angles -= 360.0 * np.round(angles[:, :1] / 360.0)
        if np.any(np.abs(angles) > 10.0):
            print("OrcaFlex platform mean/RMS omitted: rotation outside "
                "small-angle range.")
        else:
            statistics["OrcaFlex"] = (
                np.mean(angles, axis=1), np.sqrt(np.mean(angles ** 2, axis=1))
            )

    if not statistics:
        print("No verified platform rotation means available; skipping mean/RMS plots.")
        return

    for index, label in enumerate(("mean", "total_rms")):
        figure, axis = plt.subplots(figsize=(8, 5), constrained_layout=True)
        positions = np.arange(len(ROTATIONAL_DOFS))
        width = 0.8 / len(statistics)
        for series_index, (method, values) in enumerate(statistics.items()):
            offset = (series_index - (len(statistics) - 1) / 2) * width
            axis.bar(positions + offset, values[index], width,
                     label=method, color=COLORS[method])
        axis.set_xticks(
            positions, [dof.capitalize() for dof in ROTATIONAL_DOFS]
        )
        axis.set_ylabel("Rotation [deg]")
        axis.set_title("Platform rotation " +
                   ("mean" if index == 0 else "total RMS"))
        axis.set_xlabel("RAFT equilibrium; OrcaFlex time-history mean")
        axis.grid(axis="y", alpha=0.25)
        axis.spines[["top", "right"]].set_visible(False)
        axis.legend(fontsize=8)
        path = OUTPUT_DIR / f"platform_rotation_{label}.png"
        figure.savefig(path, dpi=200)
        plt.close(figure)
        print(f"Saved: {path}")
    print("Platform mean: RAFT equilibrium vs OrcaFlex time-history mean; "
          "RMS uses a small-angle approximation for RAFT dynamics.")
    print("Nacelle mean/RMS omitted: reference orientation is not verified.")


def plot_psd_comparison(method_rows: dict, orcaflex_data: dict) -> None:
    spectra = {}
    for method in method_rows:
        path = METHOD_FILES[method]
        psd_path = path.with_name(f"{path.stem}_psd.csv")
        if not psd_path.is_file():
            print(f"PSD unavailable for {method}: {psd_path}. "
                "Rerun run_Raft.py.")
            continue
        spectra[method] = read_csv(psd_path)

    if not spectra and not orcaflex_data:
        print("No PSD data available; skipping PSD plots.")
        return

    for location in ("platform", "nacelle"):
        for response in RESPONSES:
            figure, axes = plt.subplots(
                2, 3, figsize=(15, 8), constrained_layout=True
            )
            for axis, dof in zip(
                axes.flat, TRANSLATIONAL_DOFS + ROTATIONAL_DOFS
            ):
                for method, rows in spectra.items():
                    selected = [
                        row for row in rows
                        if row["location"] == location and row["dof"] == dof
                        and row["response"] == response
                    ]
                    if not selected:
                        raise ValueError(
                            f"Missing PSD for {method}: "
                            f"{location}/{dof}/{response}"
                        )
                    selected.sort(key=lambda row: float(row["frequency_hz"]))
                    axis.plot([float(row["frequency_hz"]) for row in selected],
                              [float(row["psd"]) for row in selected],
                              label=method, color=COLORS[method])

                if orcaflex_data:
                    time, channels = orcaflex_data[location]
                    steps = np.diff(time)
                    if (len(steps) == 0 or np.any(steps <= 0)
                            or not np.allclose(steps, steps[0])):
                        raise ValueError(
                            f"OrcaFlex {location} time must be evenly spaced "
                            "and increasing"
                        )
                    channel, scale = ORCAFLEX_CHANNELS[location][response][dof]
                    sample_rate = 1.0 / steps[0]
                    nperseg = min(len(time), max(2, round(sample_rate / 0.005)))
                    frequency, density = welch(
                        channels[channel] * scale, fs=sample_rate,
                        nperseg=nperseg, detrend="constant",
                    )
                    axis.plot(
                        frequency, density, label="OrcaFlex",
                        color=COLORS["OrcaFlex"],
                    )

                unit = "deg" if dof in ROTATIONAL_DOFS else "m"
                unit += {
                    "position": "", "velocity": "/s", "acceleration": "/s^2"
                }[response]
                axis.set_title(dof.capitalize())
                axis.set_xlabel("Frequency [Hz]")
                axis.set_ylabel(f"PSD [({unit})^2/Hz]")
                axis.set_xlim(0, 0.5)
                axis.grid(alpha=0.25)
                axis.spines[["top", "right"]].set_visible(False)
            axes.flat[0].legend(fontsize=8)
            figure.suptitle(
                f"{location.capitalize()} {response} PSD comparison"
            )
            path = OUTPUT_DIR / f"{location}_{response}_psd.png"
            figure.savefig(path, dpi=200)
            plt.close(figure)
            print(f"Saved: {path}")


def main() -> None:
    enabled_methods = {
        "Strip theory": PLOT_STRIP_THEORY,
        "Potential theory": PLOT_POTENTIAL_THEORY,
        "Potential + strip": PLOT_POTENTIAL_STRIP,
    }
    method_rows = {
        method: read_csv(path)
        for method, path in METHOD_FILES.items()
        if enabled_methods[method]
    }
    series_count = len(method_rows) + int(PLOT_ORCAFLEX)
    if not series_count:
        raise ValueError("Enable at least one plot series")
    orcaflex_channels = {}
    orcaflex_data = {}
    if PLOT_ORCAFLEX:
        orcaflex_data = {
            "platform": read_orcaflex(ORCAFLEX_PLATFORM),
            "nacelle": read_orcaflex(ORCAFLEX_NACELLE),
        }
        orcaflex_channels = {
            location: data[1] for location, data in orcaflex_data.items()
        }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for location in ("platform", "nacelle"):
        figure, axes = plt.subplots(
            3,
            2,
            figsize=(15, 12),
            constrained_layout=True,
        )

        for row_index, response in enumerate(RESPONSES):
            for column, (channel_type, dofs) in enumerate((
                ("Translation", TRANSLATIONAL_DOFS),
                ("Rotational", ROTATIONAL_DOFS),
            )):
                axis = axes[row_index, column]
                x_positions = range(len(dofs))
                width = 0.18
                base_unit = "m" if channel_type == "Translation" else "deg"
                suffix = {
                    "position": "", "velocity": "/s", "acceleration": "/s^2"
                }[response]
                units = {base_unit + suffix}

                for method_index, (method, rows) in enumerate(
                    method_rows.items()
                ):
                    values = []
                    for dof in dofs:
                        value, unit = result_value(
                            rows, location, dof, response
                        )
                        values.append(value)
                        units.add(unit)

                    axis.bar(
                        [position + (method_index - (series_count - 1) / 2)
                         * width
                         for position in x_positions],
                        values,
                        width,
                        label=method,
                        color=COLORS[method],
                    )

                if PLOT_ORCAFLEX:
                    orca_values = []
                    for dof in dofs:
                        channel_name, scale = (
                            ORCAFLEX_CHANNELS[location][response][dof]
                        )
                        channel_data = (
                            orcaflex_channels[location][channel_name]
                        )
                        orca_values.append(
                            float(np.std(channel_data, ddof=1) * scale)
                        )

                    axis.bar(
                        [position + (len(method_rows) - (series_count - 1) / 2)
                         * width
                         for position in x_positions],
                        orca_values,
                        width,
                        label="OrcaFlex",
                        color=COLORS["OrcaFlex"],
                    )

                axis.set_xticks(
                    list(x_positions),
                    [dof.capitalize() for dof in dofs],
                )
                axis.set_title(
                    f"{response.capitalize()} - {channel_type}"
                )
                axis.set_ylabel(
                    "Standard deviation [" + ", ".join(sorted(units)) + "]"
                )
                axis.grid(axis="y", alpha=0.25)
                axis.spines[["top", "right"]].set_visible(False)

                if row_index == 0:
                    axis.legend(fontsize=8)

        figure.suptitle(
            f"RAFT Methods vs OrcaFlex - {location.capitalize()} Response",
            fontsize=14,
        )
        output_path = OUTPUT_DIR / f"{location}_three_method_std.png"
        figure.savefig(output_path, dpi=200)
        plt.close(figure)
        print(f"Saved: {output_path}")

    plot_platform_rotation_statistics(method_rows, orcaflex_data)
    plot_psd_comparison(method_rows, orcaflex_data)

    timing_methods = []
    timing_values = []
    for method, rows in method_rows.items():
        unique_times = {
            float(row["total_s"])
            for row in rows
            if row["total_s"]
        }
        if len(unique_times) != 1:
            raise ValueError(f"Inconsistent total_s values for {method}")
        timing_methods.append(method)
        timing_values.append(unique_times.pop())

    if not timing_methods:
        return

    figure, axis = plt.subplots(figsize=(8, 5), constrained_layout=True)
    axis.bar(
        timing_methods, timing_values,
        color=[COLORS[method] for method in timing_methods],
    )
    axis.set_ylabel("Total analysis wall time [s]")
    axis.set_title("RAFT Computation Time Comparison")
    axis.grid(axis="y", alpha=0.25)
    axis.spines[["top", "right"]].set_visible(False)

    timing_path = OUTPUT_DIR / "three_method_timing.png"
    figure.savefig(timing_path, dpi=200)
    plt.close(figure)
    print(f"Saved: {timing_path}")


if __name__ == "__main__":
    main()
