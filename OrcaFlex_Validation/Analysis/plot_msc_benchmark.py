"""Plot the Case 1 MSc benchmark spectra from RAFT and OrcaFlex exports.

Run from the repository root after ``raft_msc_benchmark.py`` has produced
``case1_psd.csv``:

    python OrcaFlex_Validation/Analysis/plot_msc_benchmark.py
"""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.signal import welch

import matplotlib
matplotlib.use("Agg")


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = ROOT / "OrcaFlex_Validation" / "Comparison" / "msc_benchmark"
DEFAULT_PLATFORM = DEFAULT_DATA / "VolTurnUS_Dir0_Hs2m_Tp7s_1.csv"
DEFAULT_NACELLE = DEFAULT_DATA / "Nacelle_Dir0_Hs2m_Tp7s_1.csv"
DEFAULT_RAFT = DEFAULT_DATA / "case1_psd.csv"
DEFAULT_OUTPUT = DEFAULT_DATA / "plots_case1"

CHANNELS = {
    "displacement": {
        "platform": [
            ("surge", "X", "surge", "m", 1.0),
            ("heave", "Z", "heave", "m", 1.0),
            ("pitch", "Rotation 2", "pitch", "deg", 1.0),
        ],
        "nacelle": [
            ("surge", "X", "nac_surge", "m", 1.0),
            ("heave", "Z", "nac_heave", "m", 1.0),
        ],
    },
    "velocity": {
        "platform": [
            ("surge", "GX velocity", "surge", "m/s", 1.0),
            ("heave", "GZ velocity", "heave", "m/s", 1.0),
            (
                "pitch", "y angular velocity", "pitch", "deg/s",
                180.0 / np.pi,
            ),
        ],
        "nacelle": [
            ("surge", "GX velocity", "nac_surge", "m/s", 1.0),
            ("heave", "GZ velocity", "nac_heave", "m/s", 1.0),
        ],
    },
    "acceleration": {
        "platform": [
            ("surge", "GX acceleration", "surge", "m/s^2", 1.0),
            ("heave", "GZ acceleration", "heave", "m/s^2", 1.0),
            (
                "pitch", "y angular acceleration", "pitch", "deg/s^2",
                180.0 / np.pi,
            ),
        ],
        "nacelle": [
            ("surge", "GX acceleration", "nac_surge_acc", "m/s^2", 1.0),
            ("heave", "GZ acceleration", "nac_heave", "m/s^2", 1.0),
        ],
    },
}


def read_orcaflex(path: Path) -> tuple[np.ndarray, dict[str, np.ndarray]]:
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
    header = [name.strip() for name in rows[headers[0]]]
    data = np.asarray(
        [
            [float(value) for value in row]
            for row in rows[headers[0] + 1:]
            if row
        ],
        dtype=float,
    )
    if data.ndim != 2 or data.shape[1] != len(header):
        raise ValueError(f"Malformed numeric table in {path}.")
    time = data[:, header.index("Time")]
    dt = np.diff(time)
    if np.any(dt <= 0.0) or not np.allclose(
        dt, np.median(dt), rtol=1e-6, atol=1e-9
    ):
        raise ValueError(f"Time must be increasing and uniform in {path}.")
    return time, {name: data[:, i] for i, name in enumerate(header)}


def read_raft(path: Path) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"RAFT PSD file is empty: {path}")
    frequency = np.asarray([float(row["freq_hz"]) for row in rows])
    values = {
        key: np.asarray([float(row[f"{key}_psd"]) for row in rows])
        for key in (
            "surge", "heave", "pitch", "nac_surge", "nac_heave",
            "nac_surge_acc",
        )
    }
    return frequency, values


def raft_psd_for(quantity: str, key: str, frequency: np.ndarray,
                 values: dict[str, np.ndarray]) -> np.ndarray:
    if key == "nac_surge_acc":
        return values[key]
    source_key = key.removesuffix("_acc")
    source = values[source_key]
    omega = 2.0 * np.pi * frequency
    if quantity == "velocity":
        return source * omega**2
    if quantity == "acceleration":
        return source * omega**4
    return source


def plot_group(quantity: str, channels: list[tuple], of_channels: dict,
               raft_frequency: np.ndarray, raft_values: dict,
               sample_rate: float, output: Path,
               max_frequency: float) -> list[dict]:
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(
        1, len(channels), figsize=(6.2 * len(channels), 5),
        constrained_layout=True, squeeze=False,
    )
    metrics = []
    for axis, (key, channel, raft_key, unit, of_scale) in zip(
        axes.flat, channels
    ):
        if channel not in of_channels:
            raise ValueError(f"OrcaFlex channel {channel!r} is missing.")
        signal = of_channels[channel] * of_scale
        frequency, density = welch(
            signal, fs=sample_rate, window="hann", nperseg=len(signal),
            detrend="constant",
        )
        raft_density = raft_psd_for(
            quantity, raft_key, raft_frequency, raft_values
        )
        if unit.startswith("deg"):
            raft_density = raft_density * (180.0 / np.pi) ** 2
        upper = min(
            max_frequency, float(frequency[-1]), float(raft_frequency[-1])
        )
        lower = max(float(frequency[1]), float(raft_frequency[0]))
        if lower >= upper:
            raise ValueError(f"No common PSD band for {quantity} {key}.")

        of_mask = (
            (frequency >= lower) & (frequency <= upper) & (density > 0.0)
        )
        raft_mask = (
            (raft_frequency >= lower)
            & (raft_frequency <= upper)
            & (raft_density > 0.0)
        )
        of_peak = float(np.max(density[of_mask]))
        raft_peak = float(np.max(raft_density[raft_mask]))
        axis.loglog(
            frequency[of_mask & (density > of_peak * 1e-10)],
            density[of_mask & (density > of_peak * 1e-10)],
            label="OrcaFlex Welch PSD", color="tab:blue",
        )
        axis.loglog(
            raft_frequency[raft_mask & (raft_density > raft_peak * 1e-10)],
            raft_density[raft_mask & (raft_density > raft_peak * 1e-10)],
            label="RAFT PSD", color="tab:orange",
        )
        axis.set(
            title=key.capitalize(), xlabel="Frequency [Hz]",
            ylabel=f"PSD [{unit}^2/Hz]", xlim=(lower, upper),
        )
        axis.grid(True, which="both", alpha=0.25)
        axis.legend(fontsize=8)

        points = np.unique(np.concatenate((
            [lower], frequency[(frequency > lower) & (frequency < upper)],
            [upper],
        )))
        of_std = float(np.sqrt(max(
            np.trapezoid(np.interp(points, frequency, density), points), 0.0
        )))
        raft_points = np.unique(np.concatenate((
            [lower],
            raft_frequency[
                (raft_frequency > lower) & (raft_frequency < upper)
            ],
            [upper],
        )))
        raft_std = float(np.sqrt(max(
            np.trapezoid(
                np.interp(raft_points, raft_frequency, raft_density),
                raft_points,
            ),
            0.0,
        )))
        metrics.append({
            "quantity": quantity, "dof": key, "orcaflex_channel": channel,
            "unit": unit, "frequency_min_hz": lower,
            "frequency_max_hz": upper, "orcaflex_band_std": of_std,
            "raft_band_std": raft_std, "difference": of_std - raft_std,
            "difference_percent": (
                100.0 * (of_std - raft_std) / raft_std
                if raft_std > 1e-8 else None
            ),
        })

    figure.suptitle(f"MSc Case 1: {quantity.replace('_', ' ')}")
    figure.savefig(output / f"case1_{quantity}_psd.png", dpi=170)
    plt.close(figure)
    return metrics


def plot_quantity_stddev(quantity: str, channel_groups: dict,
                         platform: dict, nacelle: dict,
                         raft_frequency: np.ndarray,
                         raft_values: dict, sample_rate: float,
                         output: Path, max_frequency: float) -> list[dict]:
    import matplotlib.pyplot as plt

    records = []
    panels = [
        (body, channel)
        for body in ("platform", "nacelle")
        for channel in channel_groups[body]
    ]
    figure, axes = plt.subplots(
        1, len(panels), figsize=(4.5 * len(panels), 4.8),
        constrained_layout=True, squeeze=False,
    )

    for axis, (body, spec) in zip(axes.flat, panels):
        dof, channel, raft_key, unit, of_scale = spec
        of_channels = platform if body == "platform" else nacelle
        signal = of_channels[channel] * of_scale
        of_frequency, of_density = welch(
            signal, fs=sample_rate, window="hann", nperseg=len(signal),
            detrend="constant",
        )
        raft_density = raft_psd_for(
            quantity, raft_key, raft_frequency, raft_values
        )
        if unit.startswith("deg"):
            raft_density = raft_density * (180.0 / np.pi) ** 2
        lower = max(float(of_frequency[1]), float(raft_frequency[0]))
        upper = min(
            max_frequency, float(of_frequency[-1]), float(raft_frequency[-1])
        )
        if lower >= upper:
            raise ValueError(f"No common frequency band for {body} {dof}.")

        of_points = np.unique(np.concatenate((
            [lower], of_frequency[
                (of_frequency > lower) & (of_frequency < upper)
            ], [upper],
        )))
        raft_points = np.unique(np.concatenate((
            [lower], raft_frequency[
                (raft_frequency > lower) & (raft_frequency < upper)
            ], [upper],
        )))
        of_std = float(np.sqrt(max(np.trapezoid(
            np.interp(of_points, of_frequency, of_density), of_points
        ), 0.0)))
        raft_std = float(np.sqrt(max(np.trapezoid(
            np.interp(raft_points, raft_frequency, raft_density), raft_points
        ), 0.0)))

        axis.bar(
            [0], [of_std], width=0.62, label="OrcaFlex StdDev",
            color="tab:blue",
        )
        axis.bar(
            [1], [raft_std], width=0.62, label="RAFT StdDev",
            color="tab:orange",
        )
        axis.set_xticks([0, 1], ["OrcaFlex", "RAFT"])
        axis.set_ylabel(f"Common-band StdDev [{unit}]")
        axis.set_title(f"{body.capitalize()} {dof.capitalize()}")
        axis.grid(axis="y", alpha=0.25)
        axis.set_axisbelow(True)
        axis.legend(fontsize=8)

        records.append({
            "quantity": quantity, "body": body, "dof": dof,
            "orcaflex_channel": channel, "unit": unit,
            "frequency_min_hz": lower, "frequency_max_hz": upper,
            "orcaflex_std": of_std, "raft_std": raft_std,
            "difference": of_std - raft_std,
            "difference_percent": (
                100.0 * (of_std - raft_std) / raft_std
                if raft_std > 1e-8 else None
            ),
        })

    figure.suptitle(f"MSc Case 1: {quantity.capitalize()} StdDev comparison")
    figure.savefig(output / f"case1_{quantity}_stddev.png", dpi=170)
    plt.close(figure)
    return records


def plot_std_comparison(
    group_name: str, metrics: list[dict], output: Path
) -> None:
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(
        1, len(metrics), figsize=(5.0 * len(metrics), 4.8),
        constrained_layout=True, squeeze=False,
    )
    for axis, row in zip(axes.flat, metrics):
        axis.bar(
            [0], [row["orcaflex_band_std"]], width=0.62,
            label="OrcaFlex StdDev", color="tab:blue",
        )
        axis.bar(
            [1], [row["raft_band_std"]], width=0.62,
            label="RAFT StdDev", color="tab:orange",
        )
        axis.set_xticks([0, 1], ["OrcaFlex", "RAFT"])
        axis.set_ylabel(f"Band-limited StdDev [{row['unit']}]")
        axis.set_title(row["dof"].capitalize())
        axis.grid(axis="y", alpha=0.25)
        axis.set_axisbelow(True)
        axis.legend(fontsize=8)
        axis.text(
            0.5, 0.97,
            f"{row['difference_percent']:.1f}% difference"
            if row["difference_percent"] is not None
            else "RAFT near zero",
            transform=axis.transAxes, ha="center", va="top", fontsize=9,
        )

    figure.suptitle(
        f"MSc Case 1: {group_name.replace('_', ' ')} StdDev comparison"
    )
    figure.savefig(output / f"case1_{group_name}_stddev.png", dpi=170)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--platform", type=Path, default=DEFAULT_PLATFORM)
    parser.add_argument("--nacelle", type=Path, default=DEFAULT_NACELLE)
    parser.add_argument("--raft-psd", type=Path, default=DEFAULT_RAFT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--max-frequency", type=float, default=4.0)
    args = parser.parse_args()
    for path in (args.platform, args.nacelle, args.raft_psd):
        if not path.is_file():
            raise FileNotFoundError(path)

    platform_time, platform = read_orcaflex(args.platform)
    nacelle_time, nacelle = read_orcaflex(args.nacelle)
    if not np.allclose(platform_time, nacelle_time, rtol=0.0, atol=1e-9):
        raise ValueError(
            "Platform and nacelle exports have different time grids."
        )
    raft_frequency, raft_values = read_raft(args.raft_psd)
    args.output.mkdir(parents=True, exist_ok=True)
    sample_rate = 1.0 / float(np.median(np.diff(platform_time)))

    metrics = []
    for quantity, channel_groups in CHANNELS.items():
        group_metrics = plot_quantity_stddev(
            quantity, channel_groups, platform, nacelle, raft_frequency,
            raft_values, sample_rate, args.output, args.max_frequency,
        )
        metrics.extend(group_metrics)

    metrics_path = args.output / "case1_stddev_metrics.csv"
    with metrics_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)
    print(f"Saved three Case 1 StdDev comparison plots to {args.output}")


if __name__ == "__main__":
    main()
