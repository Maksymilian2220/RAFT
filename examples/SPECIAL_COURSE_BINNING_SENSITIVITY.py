"""Run the special-course RAFT model with progressively finer wave bins.

The input is the retained special-course event raster.  Its event counts are
aggregated into coarser Hs/Tp bins before each RAFT run, so probabilities are
preserved while the number of wave cases changes.

Run from the repository root:

    python examples/SPECIAL_COURSE_BINNING_SENSITIVITY.py

The default sequence starts at 1 m / 1 s and refines to the native
0.25 m / 0.25 s raster.  Use ``--self-test`` to validate the aggregation
without running RAFT.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

try:
    from SPECIAL_COURSE import KEYS_DEFAULT, REPO_ROOT, load_design, run
except ModuleNotFoundError:
    from examples.SPECIAL_COURSE import KEYS_DEFAULT, REPO_ROOT, load_design, run


DEFAULT_INPUT = (
    REPO_ROOT / "Pre_Processing" / "wave_results_2006_2025"
    / "raft_event_raster.csv"
)
DEFAULT_OUTPUT = REPO_ROOT / "results" / "special_course_binning_sensitivity"
BINNING_STEPS = ((1.0, 1.0), (0.5, 0.5), (0.25, 0.25))
RESPONSE_NAMES = ("surge_std", "sway_std", "heave_std", "roll_std", "pitch_std", "yaw_std")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--bins",
        nargs="+",
        default=["1,1", "0.5,0.5", "0.25,0.25"],
        metavar="HS_M,TP_S",
        help="Coarse-to-fine bin widths, for example 1,1 0.5,0.5 0.25,0.25",
    )
    parser.add_argument("--self-test", action="store_true")
    return parser.parse_args()


def parse_bins(values: list[str]) -> tuple[tuple[float, float], ...]:
    result = []
    for value in values:
        try:
            hs_width, tp_width = (float(part) for part in value.split(","))
        except ValueError as error:
            raise ValueError(f"Invalid bin specification: {value!r}") from error
        if hs_width <= 0 or tp_width <= 0:
            raise ValueError(f"Bin widths must be positive: {value!r}")
        result.append((hs_width, tp_width))
    if not result:
        raise ValueError("At least one bin width is required")
    return tuple(result)


def read_event_raster(path: Path) -> list[dict[str, float]]:
    required = {
        "hs_center_m", "tp_center_s", "retained_count",
        "retained_conditional_probability",
    }
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or not required <= set(reader.fieldnames):
            raise ValueError(f"{path} must contain columns {sorted(required)}")
        rows = []
        for record in reader:
            count = float(record["retained_count"])
            hs = float(record["hs_center_m"])
            tp = float(record["tp_center_s"])
            probability = float(record["retained_conditional_probability"])
            if count > 0 and np.isfinite(hs) and np.isfinite(tp) and probability > 0:
                rows.append({"hs": hs, "tp": tp, "count": count, "probability": probability})
    if not rows:
        raise ValueError(f"No retained event rows found in {path}")
    return rows


def aggregate_bins(
    source_rows: list[dict[str, float]], hs_width: float, tp_width: float
) -> tuple[list[list[object]], np.ndarray, dict[str, float]]:
    groups: dict[tuple[int, int], dict[str, float]] = defaultdict(
        lambda: {"count": 0.0, "probability": 0.0, "hs_weight": 0.0, "tp_weight": 0.0}
    )
    for row in source_rows:
        hs_index = int(np.floor(row["hs"] / hs_width + 1e-12))
        tp_index = int(np.floor(row["tp"] / tp_width + 1e-12))
        group = groups[(hs_index, tp_index)]
        group["count"] += row["count"]
        group["probability"] += row["probability"]
        group["hs_weight"] += row["probability"] * row["hs"]
        group["tp_weight"] += row["probability"] * row["tp"]

    rows = []
    probabilities = []
    hs_error = []
    tp_error = []
    for (hs_index, tp_index), group in sorted(groups.items()):
        hs_center = (hs_index + 0.5) * hs_width
        tp_center = (tp_index + 0.5) * tp_width
        probability = group["probability"]
        rows.append([
            10.0, 0.0, 0.0, "parked", 0.0, "JONSWAP",
            tp_center, hs_center, 0.0,
        ])
        probabilities.append(probability)
        hs_error.append(abs(hs_center - group["hs_weight"] / probability))
        tp_error.append(abs(tp_center - group["tp_weight"] / probability))

    probabilities_array = np.asarray(probabilities, dtype=float)
    probabilities_array /= probabilities_array.sum()
    diagnostics = {
        "case_count": float(len(rows)),
        "effective_case_count": float(1.0 / np.sum(probabilities_array**2)),
        "max_case_probability": float(np.max(probabilities_array)),
        "weighted_hs_center_error_m": float(
            np.average(hs_error, weights=probabilities_array)
        ),
        "weighted_tp_center_error_s": float(
            np.average(tp_error, weights=probabilities_array)
        ),
    }
    return rows, probabilities_array, diagnostics


def run_binning_sensitivity(
    input_path: Path, output_dir: Path, binning_steps: tuple[tuple[float, float], ...]
) -> list[dict[str, float]]:
    source_rows = read_event_raster(input_path)
    design = load_design()
    results = []
    for hs_width, tp_width in binning_steps:
        cases, probabilities, diagnostics = aggregate_bins(
            source_rows, hs_width, tp_width
        )
        sensitivity_design = dict(design)
        sensitivity_design["cases"] = {
            "keys": list(KEYS_DEFAULT),
            "data": cases,
        }
        model = run(sensitivity_design, display=0)
        response_values = {}
        for name in RESPONSE_NAMES:
            values = np.asarray([
                float(np.asarray(case_metrics[0][name]).squeeze())
                for case_metrics in model.results["case_metrics"].values()
            ])
            response_values[f"weighted_{name}"] = float(
                np.sqrt(np.sum(probabilities * values**2))
            )
            response_values[f"max_{name}"] = float(np.max(values))
        results.append({
            "hs_bin_width_m": hs_width,
            "tp_bin_width_s": tp_width,
            **diagnostics,
            **response_values,
        })
    reference = results[-1]
    for result in results:
        for name in RESPONSE_NAMES:
            reference_value = reference[f"weighted_{name}"]
            result[f"weighted_{name}_relative_to_finest_pct"] = (
                100.0 * (result[f"weighted_{name}"] - reference_value)
                / max(abs(reference_value), 1e-12)
            )
    return results


def write_results(
    results: list[dict[str, float]], output_dir: Path, input_path: Path
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "binning_sensitivity.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    (output_dir / "metadata.json").write_text(
        json.dumps(
            {
                "input": str(input_path),
                "binning_order": "coarse to fine",
                "response_metric": (
                    "weighted response is sqrt(sum(probability * case_std^2)); "
                    "max response is the maximum individual case standard deviation"
                ),
                "results": results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def self_test() -> None:
    source = [
        {"hs": 0.125, "tp": 3.875, "count": 2.0, "probability": 0.5},
        {"hs": 0.375, "tp": 3.925, "count": 2.0, "probability": 0.5},
    ]
    cases, probabilities, diagnostics = aggregate_bins(source, 1.0, 1.0)
    assert len(cases) == 1
    assert np.isclose(probabilities.sum(), 1.0)
    assert diagnostics["case_count"] == 1.0
    _, fine_probabilities, fine_diagnostics = aggregate_bins(source, 0.25, 0.25)
    assert len(fine_probabilities) == 2
    assert fine_diagnostics["case_count"] == 2.0


def main() -> None:
    args = parse_args()
    if args.self_test:
        self_test()
        print("Special-course binning sensitivity self-test passed")
        return
    results = run_binning_sensitivity(
        args.input, args.output_dir, parse_bins(args.bins)
    )
    write_results(results, args.output_dir, args.input)
    print(f"Saved binning sensitivity results to {args.output_dir}")


if __name__ == "__main__":
    main()
