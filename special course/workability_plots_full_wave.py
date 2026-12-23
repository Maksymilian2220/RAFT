
"""Plot sea-state contours and KPIs from case_workability.csv, without rerunning RAFT.

Run ``python workability_plots.py`` or pass the directory containing the CSV.
Missing sea-state bins stay masked rather than being interpolated.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap, TwoSlopeNorm
from matplotlib.patches import Patch

G = 9.81
HOURS = 8760.0
# RMS acceleration limits [m/s^2]. Nordforsk transit passenger: 0.04 g lateral, 0.05 g vertical.
LIMITS = {
    "nacelle_horizontal": 0.04 ,
    "nacelle_vertical": 0.05 ,
    "platform_low_frequency_horizontal": 0.04*G ,
    "boat_landing_horizontal": 0.04*G ,
    "boat_landing_vertical": 0.05 *G,
} 

default_dir = Path(__file__).resolve().parent / "results" / "workability_2006_2025"
folder = Path(sys.argv[1]) if len(sys.argv) > 1 else default_dir
df = pd.read_csv(folder / "case_workability.csv")

ratios = pd.DataFrame(
    {name: df[f"{name}_accel_rms_m_s2"] / limit for name, limit in LIMITS.items()}
)
hours = df["probability"] * HOURS
workable = (ratios <= 1).all(axis=1)

kpi = pd.DataFrame({
    "limit_m_s2": pd.Series(LIMITS),
    "max_rms_m_s2": {n: df[f"{n}_accel_rms_m_s2"].max() for n in LIMITS},
    "max_ratio": ratios.max(),
    "hours_exceeded_per_year": {n: hours[ratios[n] > 1].sum() for n in LIMITS},
})
kpi.to_csv(folder / "kpi_check.csv")
print(kpi.round(3).to_string())
print(f"\nWorkable:     {hours[workable].sum():8.1f} h/year")
print(f"Non-workable: {hours[~workable].sum():8.1f} h/year")
print(f"Unclassified: {HOURS - hours.sum():8.1f} h/year")

x, y = df["wave_period_s"], df["wave_height_m"]
periods = np.sort(x.unique())
heights = np.sort(y.unique())


def contour_grid(values):
    grid = pd.DataFrame({
        "period": x,
        "height": y,
        "value": np.asarray(values, dtype=float),
    }).pivot(index="height", columns="period", values="value")
    grid = grid.reindex(index=heights, columns=periods)
    return np.ma.masked_invalid(grid.to_numpy())


def set_sea_state_axes(axis):
    axis.set(
        xlabel="Tp [s]",
        ylabel="Hs [m]",
        xlim=(periods[0], periods[-1]),
        ylim=(heights[0], heights[-1]),
    )


# 1) Show annual occurrence and the workable region without filling absent bins.
fig, ax = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
occurrence = contour_grid(hours)
occurrence_levels = np.linspace(0.0, float(occurrence.max()), 21)
occurrence_plot = ax[0].contourf(
    periods,
    heights,
    occurrence,
    levels=occurrence_levels,
    cmap="viridis",
    extend="max",
)
fig.colorbar(occurrence_plot, ax=ax[0], label="hours/year")
ax[0].set_title("Occurrence")

workability = contour_grid(workable.astype(float))
ax[1].contourf(
    periods,
    heights,
    workability,
    levels=(-0.5, 0.5, 1.5),
    cmap=ListedColormap(("tab:red", "tab:green")),
)
if np.any(workable) and np.any(~workable):
    ax[1].contour(
        periods,
        heights,
        workability,
        levels=(0.5,),
        colors="black",
        linewidths=0.8,
    )
ax[1].set_title("Workability")
ax[1].legend(handles=[
    Patch(color="tab:green", label="workable"),
    Patch(color="tab:red", label="not workable"),
])
for a in ax:
    set_sea_state_axes(a)
fig.savefig(folder / "contour_workability.png", dpi=180)

# 2) Utilisation (RMS / limit) for each criterion; the black contour is the limit.
fig, ax = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
vmax = max(2.0, float(ratios.max().max()))
for a, name in zip(ax.flat, LIMITS):
    grid = contour_grid(ratios[name])
    levels = np.unique(
        np.r_[np.linspace(0.0, 1.0, 6), np.linspace(1.0, vmax, 13)]
    )
    utilisation_plot = a.contourf(
        periods,
        heights,
        grid,
        levels=levels,
        cmap="RdYlGn_r",
        norm=TwoSlopeNorm(vmin=0.0, vcenter=1.0, vmax=vmax),
        extend="max",
    )
    finite_values = grid.compressed()
    if finite_values.min() < 1.0 < finite_values.max():
        a.contour(
            periods,
            heights,
            grid,
            levels=(1.0,),
            colors="black",
            linewidths=0.8,
        )
    a.set_title(name.replace("_", " "))
    set_sea_state_axes(a)
ax.flat[-1].axis("off")
fig.colorbar(utilisation_plot, ax=ax, label="RMS / limit (> 1 fails)")
fig.savefig(folder / "contour_utilisation.png", dpi=180)

# 3) Which criterion costs the most hours? (they overlap, so do not add them)
fig, ax = plt.subplots(figsize=(9, 4), constrained_layout=True)
ax.barh([n.replace("_", " ") for n in kpi.index], kpi["hours_exceeded_per_year"])
ax.set(xlabel="hours/year exceeded")
fig.savefig(folder / "hours_exceeded.png", dpi=180)
print(
    f"\nSaved kpi_check.csv, contour_workability.png, "
    f"contour_utilisation.png, and hours_exceeded.png in {folder}"
)