"""Plot OrcaFlex wave-elevation FFT amplitudes against the RAFT spectrum."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter1d

try:
    from . import compare_case_folders as batch
    from . import compare_regular_wave as regular
except ImportError:
    import compare_case_folders as batch
    import compare_regular_wave as regular


CASE_ID = "JONSWAP_gamma1_Dir30_Hs2.375m_Tp18.875s_no_wind"
RESULTS = (
    batch.ORCAFLEX_ROOT / "Comparison" / "vessel_motion_nacelle_acceleration"
)


def load_raft_wave_spectrum(
    results: Path, case_id: str
) -> tuple[np.ndarray, np.ndarray]:
    path = results / "raft" / case_id / "full_frequency_response.csv"
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = [row for row in csv.DictReader(stream) if row["dof"] == "surge"]
    frequency = np.asarray([float(row["frequency_hz"]) for row in rows])
    density = np.asarray(
        [float(row["wave_psd_m2_per_rad_s"]) for row in rows]
    )
    return frequency, density


def fft_amplitude(
    time: np.ndarray, elevation: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    sample_interval = float(np.median(np.diff(time)))
    centered = elevation - np.mean(elevation)
    window = np.hanning(len(centered))
    amplitude = 2.0 * np.abs(np.fft.rfft(centered * window)) / np.sum(window)
    frequency = np.fft.rfftfreq(len(centered), d=sample_interval)
    amplitude[0] *= 0.5
    return frequency, amplitude


def plot(case_id: str, case_root: Path, results: Path, output: Path) -> None:
    cases = batch.discover_cases(
        case_root, batch.MAX_SEEDS, default_wind=0.0
    )
    case = next(item for item in cases if item["case_id"] == case_id)
    spectra = []
    common_frequency = None
    ordered_seeds = sorted(
        case["seeds"].items(), key=lambda item: int(item[0])
    )
    for seed, exports in ordered_seeds:
        path = exports.get("VolTurnUS")
        if path is None:
            continue
        time, channels = regular.read_orcaflex_export(path)
        if "Sea surface Z" not in channels:
            raise ValueError(f"Missing Sea surface Z channel in {path}.")
        frequency, amplitude = fft_amplitude(time, channels["Sea surface Z"])
        if common_frequency is None:
            common_frequency = frequency
        elif not np.allclose(frequency, common_frequency):
            raise ValueError(
                "OrcaFlex seeds have different FFT frequency grids."
            )
        spectra.append(amplitude)
    if not spectra or common_frequency is None:
        raise ValueError(
            f"No VolTurnUS wave-elevation exports found for {case_id}."
        )

    raft_frequency, raft_density = load_raft_wave_spectrum(results, case_id)
    raft_amplitude = np.zeros_like(common_frequency)
    bin_width = float(common_frequency[1] - common_frequency[0])
    max_frequency = float(raft_frequency[-1])
    for index, center in enumerate(common_frequency):
        if center <= 0.0 or center > max_frequency:
            continue
        lower = max(0.0, center - bin_width / 2.0)
        upper = min(max_frequency, center + bin_width / 2.0)
        points = np.linspace(lower, upper, 9)
        density = np.interp(points, raft_frequency, raft_density)
        variance = 2.0 * np.pi * np.trapezoid(density, points)
        raft_amplitude[index] = np.sqrt(max(2.0 * variance, 0.0))

    seed_spectra = np.asarray(spectra)
    mean_amplitude = np.mean(seed_spectra, axis=0)
    spread = np.std(seed_spectra, axis=0, ddof=1) if len(spectra) > 1 else None
    smooth_amplitude = gaussian_filter1d(mean_amplitude, sigma=2.0)
    visible = (common_frequency > 0.0) & (common_frequency <= max_frequency)

    figure, axis = plt.subplots(figsize=(11, 6), constrained_layout=True)
    axis.plot(
        common_frequency[visible], mean_amplitude[visible],
        color="tab:blue", linewidth=0.8, alpha=0.75,
        label=f"OrcaFlex FFT mean ({len(spectra)} seeds)",
    )
    if spread is not None:
        axis.fill_between(
            common_frequency[visible],
            np.maximum(mean_amplitude[visible] - spread[visible], 0.0),
            mean_amplitude[visible] + spread[visible],
            color="tab:blue", alpha=0.15, linewidth=0,
            label="OrcaFlex seed spread (1 SD)",
        )
    axis.plot(
        common_frequency[visible], smooth_amplitude[visible],
        color="tab:cyan", linewidth=1.5, label="OrcaFlex FFT (smoothed)",
    )
    axis.plot(
        common_frequency[visible], raft_amplitude[visible],
        color="tab:orange", linewidth=1.7,
        label="RAFT spectrum, grouped to FFT bins",
    )
    axis.set(
        title="Wave-elevation spectrum comparison\n"
              "JONSWAP, Hs = 2.375 m, Tp = 18.875 s, gamma = 1",
        xlabel="Frequency [Hz]",
        ylabel="Single-sided amplitude per frequency bin [m]",
        xlim=(0.0, max_frequency),
    )
    axis.grid(True, alpha=0.3)
    axis.legend()
    axis.text(
        0.99, 0.98,
        "OrcaFlex: 600 s Sea surface Z, Hann-window FFT.\n"
        "RAFT bins aggregated to the same frequency resolution.",
        transform=axis.transAxes, ha="right", va="top", fontsize=8,
        bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "none"},
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180)
    plt.close(figure)
    print(f"Saved wave-spectrum comparison to {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-id", default=CASE_ID)
    parser.add_argument("--case-root", type=Path, default=batch.ORCAFLEX_ROOT)
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument(
        "--output",
        type=Path,
        default=RESULTS / "wave_spectrum.png",
    )
    args = parser.parse_args()
    plot(
        args.case_id,
        args.case_root.resolve(),
        args.results.resolve(),
        args.output.resolve(),
    )


if __name__ == "__main__":
    main()
