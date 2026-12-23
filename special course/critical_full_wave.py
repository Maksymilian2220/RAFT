"""Run every 2006-2025 wave case at the configured wave headings."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from SPECIAL_COURSE import (
    REPO_ROOT,
    RESULTS_DIR,
    load_design,
    run_wave_direction_sensitivity,
    wave_distribution_to_cases,
)


WAVE_DISTRIBUTION = (
    REPO_ROOT / "Pre_Processing" / "wave_results_2006_2025"
    / "raft_event_raster.csv"
)
OUTPUT_DIR = RESULTS_DIR / "special_course_full"
WAVE_HEADINGS = (0.0, 15.0, 30.0, 45.0, 60.0)
SENSITIVITY_OUTPUT_NAME = "sensitivity_wave_direction_all_cases"
DOFS = ("surge", "sway", "heave", "roll", "pitch", "yaw")


def save_case_psd(model, out_dir, case_id, heading, i_case, i_fowt=0):
    metrics = model.results["case_metrics"][i_case][i_fowt]
    missing = [f"{dof}_PSD" for dof in DOFS if f"{dof}_PSD" not in metrics]
    if missing:
        raise KeyError(f"Missing {missing}. Available: {list(metrics)}")

    psd = np.stack([
        np.squeeze(metrics[f"{dof}_PSD"])
        for dof in DOFS
    ])
    frequencies = np.asarray(model.w, dtype=float)
    if psd.ndim != 2 or psd.shape[1] != frequencies.size:
        raise ValueError(
            f"PSD shape {psd.shape} does not match {frequencies.size} "
            "model frequencies"
        )

    psd_dir = Path(out_dir) / "psd"
    psd_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        psd_dir / f"case{case_id:05d}_hdg{heading:05.1f}.npz",
        w=frequencies,
        psd=psd,
        case_id=case_id,
        heading=heading,
    )


def plot_critical(out_dir, n_top=10):
    out_dir = Path(out_dir)
    runs = []
    for path in sorted((out_dir / "psd").glob("*.npz")):
        with np.load(path) as data:
            frequencies = data["w"]
            psd = np.real(data["psd"])
            area = np.sum(
                0.5 * (psd[:, 1:] + psd[:, :-1]) * np.diff(frequencies),
                axis=1,
            )
            runs.append((
                int(data["case_id"]),
                float(data["heading"]),
                frequencies,
                psd,
                np.sqrt(area),
            ))
    if not runs:
        raise FileNotFoundError(f"No PSD files in {out_dir / 'psd'}")

    fig, axes = plt.subplots(3, 2, figsize=(14, 12), sharex=True)
    for index, (dof, axis) in enumerate(zip(DOFS, axes.flat)):
        unit = "m" if index < 3 else "deg"
        top = sorted(runs, key=lambda run: run[4][index], reverse=True)[:n_top]

        print(f"\nTop {len(top)} cases for {dof}")
        for case_id, heading, frequencies, psd, std in top:
            print(
                f"  case {case_id:5d}  heading {heading:5.1f} deg  "
                f"std {std[index]:.4g} {unit}"
            )
            axis.plot(
                frequencies,
                psd[index],
                label=f"#{case_id}, {heading:.0f}°",
            )

        axis.set_title(dof.capitalize())
        axis.set_ylabel(f"PSD [{unit}²/(rad/s)]")
        axis.grid(alpha=0.3)
        axis.legend(fontsize=7, ncol=2)

    for axis in axes[-1]:
        axis.set_xlabel("ω [rad/s]")
    fig.tight_layout()
    plot_path = out_dir / "critical_cases_psd.png"
    fig.savefig(plot_path, dpi=300)
    plt.close(fig)
    print(f"Saved critical-case PSD plot to {plot_path}")


def main():
    design = load_design()
    cases, probabilities = wave_distribution_to_cases(
        csv_path=WAVE_DISTRIBUTION,
        min_prob=0.0,
    )
    case_indices = range(len(cases))
    print(
        f"Running all {len(cases)} wave cases at headings "
        f"{WAVE_HEADINGS} ({len(cases) * len(WAVE_HEADINGS)} total cases)"
    )
    model = run_wave_direction_sensitivity(
        design,
        cases,
        probabilities,
        OUTPUT_DIR,
        case_indices,
        SENSITIVITY_OUTPUT_NAME,
        headings=WAVE_HEADINGS,
    )
    sensitivity_dir = OUTPUT_DIR / SENSITIVITY_OUTPUT_NAME
    sensitivity_index = 0
    for case_index in range(len(cases)):
        for heading in WAVE_HEADINGS:
            save_case_psd(
                model,
                sensitivity_dir,
                case_index + 1,
                heading,
                i_case=sensitivity_index,
            )
            sensitivity_index += 1
    plot_critical(sensitivity_dir)


if __name__ == "__main__":
    main()
