import argparse
from pathlib import Path

import pandas as pd


DEFAULT_SOURCE = (
    Path(__file__).resolve().parents[1]
    / "special course"
    / "results"
    / "special_course_full"
    / "plot_case_summary.csv"
)
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "validation_matrix_7cases.csv"
DEFAULT_PREPROCESSING_SOURCE = (
    Path(__file__).resolve().parents[1]
    / "Pre_Processing"
    / "wave_results_2006_2025"
    / "joint_probability.csv"
)


def find_direct(
    df: pd.DataFrame,
    hs_range,
    tp_range,
    metric: str,
) -> pd.DataFrame:
    candidates = df[
        df["wave_height_m"].between(hs_range[0], hs_range[1], inclusive="both")
        & df["wave_period_s"].between(tp_range[0], tp_range[1], inclusive="both")
    ]
    return candidates


def nearest_fallback(
    df: pd.DataFrame,
    hs_range,
    tp_range,
    metric: str,
) -> pd.DataFrame:
    """Nearest Hs/Tp bin, with probability as the tie-breaker."""
    hs_target = (hs_range[0] + hs_range[1]) / 2.0
    tp_target = (tp_range[0] + tp_range[1]) / 2.0
    hs_span = max(df["wave_height_m"].max() - df["wave_height_m"].min(), 1e-12)
    tp_span = max(df["wave_period_s"].max() - df["wave_period_s"].min(), 1e-12)

    work = df.copy()
    work["_fallback_distance"] = (
        ((work["wave_height_m"] - hs_target) / hs_span) ** 2
        + ((work["wave_period_s"] - tp_target) / tp_span) ** 2
    ) ** 0.5

    selected = work.sort_values(
        ["_fallback_distance", "probability", metric],
        ascending=[True, False, False],
    ).iloc[0]
    return work.loc[[selected.name]].drop(columns="_fallback_distance")


def select_unique(
    candidates: pd.DataFrame,
    df: pd.DataFrame,
    hs_range,
    tp_range,
    metric: str,
    already: set[int],
) -> tuple[pd.DataFrame, bool]:
    candidates = candidates[~candidates["case_index"].isin(already)].copy()
    if not candidates.empty:
        selected = candidates.sort_values(
            [metric, "probability"],
            ascending=[False, False],
        ).iloc[[0]]
        return selected, False

    work = df[~df["case_index"].isin(already)].copy()
    selected = nearest_fallback(work, hs_range, tp_range, metric)
    return selected, True


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create a 7-case RAFT vs OrcaFlex validation matrix."
    )
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--preprocessing-source",
        type=Path,
        default=DEFAULT_PREPROCESSING_SOURCE,
    )
    args = parser.parse_args()

    df = pd.read_csv(args.source)
    required = {
        "case_index",
        "probability",
        "wave_height_m",
        "wave_period_s",
        "surge_std",
        "heave_std",
        "pitch_std",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"Source CSV is missing required columns: {sorted(missing)}"
        )

    response_columns = ["surge_std", "heave_std", "pitch_std"]
    maxima = df[response_columns].max()
    df["normalized_severity"] = df[response_columns].div(maxima).mean(axis=1)
    df["probability_weighted_severity"] = (
        df["probability"] * df["normalized_severity"]
    )

    roles = [
        (
            "1 - Top Probable (Calm Linear Baseline)",
            None,
            None,
            "probability",
        ),
        (
            "2 - Short-Period Steep Wave (Diffraction / QTF Slow Drift)",
            (1.5, 2.0),
            (6.0, 7.0),
            "probability",
        ),
        (
            "3 - Top Critical (Peak Operational Energy)",
            (0.0, 2.499999),
            None,
            "probability_weighted_severity",
        ),
        (
            "4 - Higher-Hs Critical (Drag Linearization Check)",
            (1.75, 2.25),
            (11.5, 12.75),
            "probability_weighted_severity",
        ),
        (
            "5 - Long-Period Swell (Near Heave/Pitch Resonance)",
            (1.5, 2.25),
            (15.0, 16.5),
            "probability",
        ),
        (
            "6 - Workability Boundary (Operational Ceiling)",
            (2.25, 2.5),
            (11.5, 13.0),
            "probability",
        ),
        (
            "7 - Severe ERA5 Bin (Preprocessing Only)",
            (3.5, 4.0),
            (10.5, 13.5),
            "probability",
        ),
    ]

    selected_rows = []
    selected_ids = set()

    for role, hs_range, tp_range, metric in roles:
        fallback = False

        if role.startswith("1 -"):
            candidates = df
        elif role.startswith("2 -"):
            candidates = find_direct(df, hs_range, (6.0, 7.0), metric)
            if candidates.empty:
                print(
                    "WARNING: short-period window [6.0, 7.0] s is empty; "
                    "widening to [5.5, 7.5] s."
                )
                candidates = find_direct(df, hs_range, (5.5, 7.5), metric)
                if candidates.empty:
                    fallback = True
        elif role.startswith("3 -"):
            candidates = df[df["wave_height_m"] < 2.5]
        elif role.startswith("7 -"):
            preprocessing = pd.read_csv(args.preprocessing_source)
            severe = preprocessing[
                preprocessing["hs_bin_lower_m"].ge(hs_range[0])
                & preprocessing["hs_bin_upper_m"].le(hs_range[1])
                & preprocessing["peak_period_bin_lower_s"].ge(tp_range[0])
                & preprocessing["peak_period_bin_upper_s"].le(tp_range[1])
            ].copy()
            if severe.empty:
                raise ValueError(
                    "No preprocessing bin found for the severe high-Hs window"
                )

            best = severe.sort_values("value", ascending=False).iloc[0]
            selected = pd.DataFrame([{
                "case_index": pd.NA,
                "probability": float(best["value"]),
                "wave_height_m": (
                    float(best["hs_bin_lower_m"])
                    + float(best["hs_bin_upper_m"])
                ) / 2.0,
                "wave_period_s": (
                    float(best["peak_period_bin_lower_s"])
                    + float(best["peak_period_bin_upper_s"])
                ) / 2.0,
                "surge_std": pd.NA,
                "sway_std": pd.NA,
                "heave_std": pd.NA,
                "roll_std": pd.NA,
                "pitch_std": pd.NA,
                "yaw_std": pd.NA,
                "normalized_severity": pd.NA,
                "probability_weighted_severity": pd.NA,
                "source_bin_id": (
                    f"Hs {best['hs_bin_lower_m']:.2f}-{best['hs_bin_upper_m']:.2f} m; "
                    f"Tp {best['peak_period_bin_lower_s']:.2f}-{best['peak_period_bin_upper_s']:.2f} s"
                ),
            }])
            fallback = True

        else:
            candidates = find_direct(df, hs_range, tp_range, metric)

        if not role.startswith("7 -"):
            if candidates.empty:
                hs_target = hs_range or (
                    df["wave_height_m"].min(),
                    df["wave_height_m"].max(),
                )
                tp_target = tp_range or (
                    df["wave_period_s"].min(),
                    df["wave_period_s"].max(),
                )
                print(
                    f"WARNING: no bins in filter window for '{role}'; "
                    "using nearest available bin."
                )
                selected = nearest_fallback(
                    df[~df["case_index"].isin(selected_ids)],
                    hs_target,
                    tp_target,
                    metric,
                )
                fallback = True
            else:
                selected, fallback = select_unique(
                    candidates,
                    df,
                    hs_range or (
                        df["wave_height_m"].min(),
                        df["wave_height_m"].max(),
                    ),
                    tp_range or (
                        df["wave_period_s"].min(),
                        df["wave_period_s"].max(),
                    ),
                    metric,
                    selected_ids,
                )

        selected = selected.copy()
        selected["role"] = role
        selected["rank"] = len(selected_rows) + 1
        selected["fallback_used"] = fallback
        selected_rows.append(selected)
        if pd.notna(selected.iloc[0]["case_index"]):
            selected_ids.add(int(selected.iloc[0]["case_index"]))

    result = pd.concat(selected_rows, ignore_index=True)
    columns = [
        "rank",
        "role",
        "fallback_used",
        "case_index",
        "probability",
        "wave_height_m",
        "wave_period_s",
        "surge_std",
        "heave_std",
        "pitch_std",
        "normalized_severity",
        "probability_weighted_severity",
        "source_bin_id",
    ]
    result = result[columns]

    display_columns = [
        "role",
        "case_index",
        "probability",
        "wave_height_m",
        "wave_period_s",
        "surge_std",
        "heave_std",
        "pitch_std",
        "probability_weighted_severity",
    ]
    print("\n7-case RAFT vs OrcaFlex validation matrix:")
    print(
        result[display_columns].to_string(
            index=False,
            formatters={
                "probability": "{:.6f}".format,
                "probability_weighted_severity": "{:.6e}".format,
            },
        )
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    print(f"\nSaved: {args.output}")


if __name__ == "__main__":
    main()
