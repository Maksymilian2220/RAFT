"""Compare a RAFT frequency-domain case with an OrcaFlex nacelle export.

Run from the repository root with the project Python environment:

    python OrcaFlex_Validation/Analysis/compare_nacelle_case.py
"""

import argparse
import csv
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import welch

matplotlib.use("Agg")


ROOT = Path(__file__).resolve().parents[2]


DEFAULT_ORCAFLEX = (
    ROOT / "OrcaFlex_Validation" / "JONSWAP_gamma1_Dir0_Hs2.375m_Tp18.875s"
    / "first order only" / "Nacelle_Dir0_Hs2.375m_Tp18.875s_1.csv"
)
DEFAULT_DESIGN = ROOT / "designs" / "VolturnUS-S_OrcaFlex.yaml"
DEFAULT_OUTPUT = (
    ROOT / "OrcaFlex_Validation" / "Comparison" / "first_order_nacelle"
)
RAFT_MOTION = {
    "surge": ("nacelle_surge_RA", "Dynamic x", "m", 1.0),
    "sway": ("nacelle_sway_RA", "Dynamic y", "m", 1.0),
    "heave": ("nacelle_heave_RA", "Dynamic z", "m", 1.0),
    "roll": ("nacelle_roll_RA", "Dynamic Rx", "deg", 180.0 / np.pi),
    "pitch": ("nacelle_pitch_RA", "Dynamic Ry", "deg", 180.0 / np.pi),
    "yaw": ("nacelle_yaw_RA", "Dynamic Rz", "deg", 180.0 / np.pi),
}
RAFT_ACCELERATION = {
    "surge": ("nacelle_surge_accel_RA", "x acceleration", "m/s^2", 1.0),
    "sway": ("nacelle_sway_accel_RA", "y acceleration", "m/s^2", 1.0),
    "heave": ("nacelle_heave_accel_RA", "z acceleration", "m/s^2", 1.0),
    "roll": (
        "nacelle_roll_accel_RA", "x angular acceleration", "deg/s^2",
        180.0 / np.pi,
    ),
    "pitch": (
        "nacelle_pitch_accel_RA", "y angular acceleration", "deg/s^2",
        180.0 / np.pi,
    ),
    "yaw": (
        "nacelle_yaw_accel_RA", "z angular acceleration", "deg/s^2",
        180.0 / np.pi,
    ),
}


def read_orcaflex_export(path: Path) -> tuple[np.ndarray, dict]:
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1252")
    rows = list(csv.reader(text.splitlines()))
    headers = [
        index for index, row in enumerate(rows)
        if row and row[0].strip() == "Time"
    ]
    if len(headers) != 1:
        raise ValueError(f"Expected one numeric Time header in {path}.")
    header_index = headers[0]
    names = [name.strip() for name in rows[header_index]]
    try:
        data = np.asarray(
            [
                [float(value) for value in row]
                for row in rows[header_index + 1:]
                if row
            ],
            dtype=float,
        )
    except ValueError as error:
        raise ValueError(f"Non-numeric OrcaFlex row in {path}.") from error
    if data.ndim != 2 or data.shape[1] != len(names) or len(data) < 4:
        raise ValueError(f"Malformed numeric table in {path}.")
    if not np.isfinite(data).all():
        raise ValueError(f"Nonfinite values in {path}.")
    time = data[:, names.index("Time")]
    intervals = np.diff(time)
    if np.any(intervals <= 0.0) or not np.allclose(
        intervals, np.median(intervals), rtol=1e-6, atol=1e-9
    ):
        raise ValueError(
            "OrcaFlex time must be increasing and uniformly sampled."
        )
    return time, {name: data[:, index] for index, name in enumerate(names)}


def run_raft(args: argparse.Namespace, channel_path: Path) -> None:
    examples_path = str(ROOT / "examples")
    if examples_path not in sys.path:
        sys.path.insert(0, examples_path)
    import special_course_single_raos as raft_exporter

    model = raft_exporter.run(
        design_path=args.design,
        period=args.tp,
        height=args.hs,
        heading=args.heading,
        wind_speed=args.wind_speed,
        turbulence=0.0,
        gamma=args.gamma,
        display=0,
        min_freq=args.min_frequency,
        max_freq=args.max_frequency,
        moor_mod=args.moor_mod,
    )
    raft_exporter.save_all_channels_csv(
        model, case_index=0, fowt_index=0, path=channel_path
    )


def load_raft_channels(path: Path, channel_names: set[str]) -> dict:
    grouped = {name: [] for name in channel_names}
    with path.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            name = row["channel"]
            if name not in grouped or not row["frequency_hz"]:
                continue
            grouped[name].append(
                (
                    float(row["frequency_hz"]),
                    complex(
                        float(row["value_real"]), float(row["value_imag"])
                    ),
                )
            )

    output = {}
    for name, points in grouped.items():
        if not points:
            raise ValueError(f"RAFT channel {name!r} is missing from {path}.")
        energy_by_frequency = {}
        for frequency, response in points:
            energy_by_frequency[frequency] = (
                energy_by_frequency.get(frequency, 0.0) + abs(response) ** 2
            )
        frequencies = np.asarray(sorted(energy_by_frequency))
        amplitudes = np.sqrt(
            np.asarray([energy_by_frequency[value] for value in frequencies])
        )
        output[name] = (frequencies, amplitudes.astype(complex))
    return output


def band_std(frequency: np.ndarray, density: np.ndarray,
             lower: float, upper: float) -> float:
    interior = frequency[(frequency > lower) & (frequency < upper)]
    points = np.concatenate(([lower], interior, [upper]))
    values = np.interp(points, frequency, density)
    return float(np.sqrt(max(np.trapezoid(values, points), 0.0)))


def make_psd_comparison(time: np.ndarray, channels: dict,
                        raft_channels: dict, output: Path,
                        lower_requested: float,
                        upper_requested: float) -> list[dict]:
    sample_rate = 1.0 / float(np.median(np.diff(time)))
    summaries = []
    for quantity, mapping in (
        ("displacement", RAFT_MOTION),
        ("acceleration", RAFT_ACCELERATION),
    ):
        figure, axes = plt.subplots(
            2, 3, figsize=(14, 8), constrained_layout=True
        )
        for axis, (dof, definition) in zip(axes.flat, mapping.items()):
            raft_name, orcaflex_name, unit, conversion = definition
            raft_frequency, raft_response = raft_channels[raft_name]
            orcaflex_signal = channels[orcaflex_name] * conversion
            frequency, density = welch(
                orcaflex_signal,
                fs=sample_rate,
                window="hann",
                nperseg=len(time),
                detrend="constant",
            )
            step = float(np.median(np.diff(raft_frequency)))
            raft_density = 0.5 * np.abs(raft_response) ** 2 / step
            lower = max(
                lower_requested, float(raft_frequency[0]), float(frequency[1])
            )
            upper = min(
                upper_requested,
                float(raft_frequency[-1]),
                float(frequency[-1]),
            )
            if lower >= upper:
                raise ValueError(
                    f"No common frequency band for {dof} {quantity}."
                )

            raft_mask = (raft_frequency >= lower) & (raft_frequency <= upper)
            raft_std = float(
                np.sqrt(0.5 * np.sum(np.abs(raft_response[raft_mask]) ** 2))
            )
            orcaflex_std = band_std(frequency, density, lower, upper)
            raw_std = float(np.std(orcaflex_signal))
            raw_mean = float(np.mean(orcaflex_signal))
            total_rms = float(np.sqrt(np.mean(orcaflex_signal ** 2)))

            raft_peak = float(np.max(raft_density))
            of_peak = float(np.max(density))
            raft_plot = raft_density > max(raft_peak * 1e-10, 1e-30)
            of_plot = density > max(of_peak * 1e-10, 1e-30)
            axis.loglog(
                frequency[of_plot], density[of_plot],
                color="tab:blue", label="OrcaFlex Welch PSD",
            )
            axis.loglog(
                raft_frequency[raft_plot], raft_density[raft_plot],
                color="tab:orange", label="RAFT PSD",
            )
            axis.set_xlim(lower, upper)
            axis.set_title(dof.capitalize())
            axis.set_xlabel("Frequency [Hz]")
            axis.set_ylabel(f"PSD [{unit}^2/Hz]")
            axis.grid(True, which="both", alpha=0.25)
            axis.legend(fontsize=8)
            summaries.append({
                "quantity": quantity,
                "dof": dof,
                "unit": unit,
                "frequency_min_hz": lower,
                "frequency_max_hz": upper,
                "orcaflex_mean": raw_mean,
                "orcaflex_std_full_record": raw_std,
                "orcaflex_total_rms": total_rms,
                "orcaflex_std_common_band": orcaflex_std,
                "raft_std_common_band": raft_std,
                "difference_orcaflex_minus_raft": orcaflex_std - raft_std,
                "difference_percent_of_raft": (
                    100.0 * (orcaflex_std - raft_std) / raft_std
                    if raft_std > 1e-8 else None
                ),
            })

        figure.suptitle(
            f"Nacelle {quantity}: OrcaFlex vs RAFT, common-band response PSD"
        )
        figure.savefig(output / f"nacelle_{quantity}_psd.png", dpi=170)
        plt.close(figure)

        quantity_rows = [
            row for row in summaries if row["quantity"] == quantity
        ]
        figure, axes = plt.subplots(
            2, 3, figsize=(14, 8), constrained_layout=True
        )
        width = 0.36
        for axis, row in zip(axes.flat, quantity_rows):
            axis.bar(
                [-width / 2], [row["orcaflex_std_common_band"]], width,
                label="OrcaFlex", color="tab:blue",
            )
            axis.bar(
                [width / 2], [row["raft_std_common_band"]], width,
                label="RAFT", color="tab:orange",
            )
            axis.set_xticks([0], [row["dof"].capitalize()])
            axis.set_ylabel(f"Band-limited StdDev [{row['unit']}]")
            axis.set_title(row["dof"].capitalize())
            axis.grid(axis="y", alpha=0.25)
            axis.set_axisbelow(True)
            axis.legend(fontsize=8)
        figure.suptitle(
            f"Nacelle {quantity}: common-band standard deviation by DOF"
        )
        figure.savefig(
            output / f"nacelle_{quantity}_std_comparison.png", dpi=170
        )
        plt.close(figure)
    return summaries


def write_report(path: Path, args: argparse.Namespace,
                 time: np.ndarray, summaries: list[dict]) -> None:
    lines = [
        "# First-order nacelle comparison: RAFT vs OrcaFlex",
        "",
        f"OrcaFlex input: `{args.orcaflex}`",
        f"RAFT design: `{args.design}`",
        f"Record: {len(time)} samples from {time[0]:.3f} to "
        f"{time[-1]:.3f} s; ",
        f"sample interval {np.median(np.diff(time)):.6f} s.",
        f"RAFT case: Hs={args.hs:g} m, Tp={args.tp:g} s, "
        f"gamma={args.gamma:g}, ",
        f"wind={args.wind_speed:g} m/s; heading={args.heading:g} deg.",
        f"RAFT grid: {args.min_frequency:g} to {args.max_frequency:g} Hz.",
        f"RAFT mooring mode: {args.moor_mod}.",
        "",
        "## Interpretation",
        "",
        "- OrcaFlex `Dynamic` motion and local acceleration are compared.",
        "  Absolute position and total RMS are separate from dynamic StdDev.",
        "- RAFT spectra come from complex frequency responses. Rotations and",
        "  angular accelerations are converted from radians to degrees.",
        "- Band-limited StdDev uses the common RAFT/OrcaFlex frequency range.",
        "- RAFT is frequency-domain; it does not reproduce OrcaFlex phases.",
        "- Nacelle reference point and axes are not proven identical. Treat ",
        "  angular results as diagnostic: OrcaFlex pitch variability is much ",
        "  larger than RAFT hub pitch in this run.",
        "- The RAFT design disables potential-flow member modeling, limiting ",
        "  hydrodynamic equivalence.",
        "- Low-frequency non-stationarity may affect full-record statistics; ",
        "  inspect PSD and time histories before interpreting differences.",
        "",
        "## Statistics",
        "",
        "| Quantity | DOF | Units | OF mean | OF full-record StdDev | "
        "OF total RMS | OF band StdDev | RAFT band StdDev | Difference |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summaries:
        lines.append(
            f"| {row['quantity']} | {row['dof']} | {row['unit']} | "
            f"{row['orcaflex_mean']:.6g} | "
            f"{row['orcaflex_std_full_record']:.6g} | "
            f"{row['orcaflex_total_rms']:.6g} | "
            f"{row['orcaflex_std_common_band']:.6g} | "
            f"{row['raft_std_common_band']:.6g} | "
            f"{row['difference_orcaflex_minus_raft']:.6g} |"
        )
    lines.extend([
        "",
        "## Figures",
        "",
        "- `nacelle_displacement_psd.png`",
        "- `nacelle_displacement_std_comparison.png`",
        "- `nacelle_acceleration_psd.png`",
        "- `nacelle_acceleration_std_comparison.png`",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--orcaflex", type=Path, default=DEFAULT_ORCAFLEX)
    parser.add_argument("--design", type=Path, default=DEFAULT_DESIGN)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--raft-channel-csv", type=Path,
                        help="Reuse an existing all-channel RAFT export.")
    parser.add_argument("--hs", type=float, default=2.375)
    parser.add_argument("--tp", type=float, default=18.875)
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--heading", type=float, default=0.0)
    parser.add_argument("--wind-speed", type=float, default=0.0)
    parser.add_argument("--min-frequency", type=float, default=0.0005)
    parser.add_argument("--max-frequency", type=float, default=0.159)
    parser.add_argument(
        "--moor-mod", type=int, choices=(0, 1, 2), default=0,
        help="MoorPy mode; default matches the prior comparison run.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.orcaflex.is_file():
        raise FileNotFoundError(args.orcaflex)
    args.output.mkdir(parents=True, exist_ok=True)
    channel_path = args.raft_channel_csv or args.output / "raft_channels.csv"
    if args.raft_channel_csv is None:
        run_raft(args, channel_path)

    time, channels = read_orcaflex_export(args.orcaflex)
    mappings = (RAFT_MOTION, RAFT_ACCELERATION)
    required_raft = {
        entry[0] for mapping in mappings for entry in mapping.values()
    }
    raft_channels = load_raft_channels(channel_path, required_raft)
    summaries = make_psd_comparison(
        time,
        channels,
        raft_channels,
        args.output,
        args.min_frequency,
        args.max_frequency,
    )
    with (args.output / "comparison_metrics.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    write_report(args.output / "comparison_report.md", args, time, summaries)
    print(f"Saved nacelle comparison results to {args.output}")


if __name__ == "__main__":
    main()
