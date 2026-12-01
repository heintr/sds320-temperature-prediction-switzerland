from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"


def savefig(fig, name, dpi=220):
    out = FIGURES / name
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out.relative_to(ROOT)}")


def make_workflow():
    fig, ax = plt.subplots(figsize=(11, 2.5))
    ax.set_xlim(0, 6)
    ax.set_ylim(0, 1)
    ax.axis("off")

    boxes = [
        ("Data", "MeteoSwiss\n2015–2024"),
        ("Features", "weather · season\nlocation · elevation"),
        ("Models", "persistence · linear\nboosted trees"),
        ("Select", "2023 validation"),
        ("Refit", "2015–2023"),
        ("Test", "2024 only"),
    ]

    xs = np.linspace(0.08, 5.15, len(boxes))
    w, h, y = 0.78, 0.54, 0.23

    for i, ((title, body), x) in enumerate(zip(boxes, xs)):
        patch = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.02,rounding_size=0.05",
            linewidth=1.2,
            facecolor="white",
        )
        ax.add_patch(patch)
        ax.text(x+w/2, y+0.36, title, ha="center", va="center",
                fontsize=12, fontweight="bold")
        ax.text(x+w/2, y+0.17, body, ha="center", va="center",
                fontsize=9.5)

        if i < len(boxes)-1:
            x2 = xs[i+1]
            arrow = FancyArrowPatch(
                (x+w+0.02, y+h/2), (x2-0.02, y+h/2),
                arrowstyle="-|>", mutation_scale=12, linewidth=1.1
            )
            ax.add_patch(arrow)

    ax.text(
        3.0, 0.05,
        "Temporal split is by target date: train 2015–2022 → validate 2023 → final test 2024",
        ha="center", va="bottom", fontsize=10
    )
    savefig(fig, "report_workflow.png", dpi=220)


def make_model_comparison():
    df = pd.read_csv(RESULTS / "test_scores_2024.csv")
    label_map = {
        "Persistence": "Persistence",
        "Linear weather-only": "Linear weather only",
        "HGB + XY + elevation": "Boosted trees + location/elevation",
        "Selected: HGB delta-T + MAE loss": "Selected boosted-tree model",
    }
    keep = list(label_map)
    d = df.set_index("model").loc[keep].reset_index()
    d["label"] = d["model"].map(label_map)

    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    y = np.arange(len(d))
    bars = ax.barh(y, d["MAE_C"])
    ax.set_yticks(y)
    ax.set_yticklabels(d["label"], fontsize=11)
    ax.invert_yaxis()
    ax.set_xlabel("2024 mean absolute error (°C)", fontsize=11)
    ax.set_xlim(0, max(d["MAE_C"]) + 0.35)
    ax.grid(axis="x", alpha=0.2)

    for bar, val in zip(bars, d["MAE_C"]):
        ax.text(val + 0.025, bar.get_y() + bar.get_height()/2,
                f"{val:.2f} °C", va="center", fontsize=10.5)

    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    savefig(fig, "report_model_comparison_2024.png")


def make_spatial_map():
    df = pd.read_csv(RESULTS / "cell_error_2024.csv")

    fig, ax = plt.subplots(figsize=(7.3, 4.9))
    sc = ax.scatter(df["E"]/1000, df["N"]/1000, c=df["MAE_C"], s=27)

    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("LV95 Easting (km)", fontsize=11)
    ax.set_ylabel("LV95 Northing (km)", fontsize=11)
    ax.tick_params(labelsize=9)
    ax.grid(alpha=0.14)

    cbar = fig.colorbar(sc, ax=ax, fraction=0.045, pad=0.02)
    cbar.set_label("2024 MAE (°C)", fontsize=11)
    cbar.ax.tick_params(labelsize=9)

    # Orientation labels: keep them off the most important cells.
    txt_kw = dict(
        fontsize=10.5, fontweight="bold", ha="center", va="center",
        path_effects=[pe.withStroke(linewidth=3.5, foreground="white")]
    )
    ax.text(2610, 1270, "Jura", **txt_kw)
    ax.text(2665, 1195, "Alps", **txt_kw)

    # Feature-oriented labels requested in review.
    ann_kw = dict(
        fontsize=9.5, fontweight="bold",
        path_effects=[pe.withStroke(linewidth=3.2, foreground="white")],
        arrowprops=dict(arrowstyle="-", lw=1.0),
    )
    ax.annotate("Lake Geneva", xy=(2535, 1140), xytext=(2505, 1185), **ann_kw)
    ax.annotate("Alpine Rhine", xy=(2760, 1210), xytext=(2800, 1260), **ann_kw)
    ax.annotate("Southern Ticino", xy=(2720, 1090), xytext=(2765, 1074), **ann_kw)

    # True 100 km scale bar because LV95 coordinates are metric.
    x0, y0 = 2500, 1082
    ax.plot([x0, x0+100], [y0, y0], linewidth=3)
    ax.plot([x0, x0], [y0-2.5, y0+2.5], linewidth=1.5)
    ax.plot([x0+100, x0+100], [y0-2.5, y0+2.5], linewidth=1.5)
    ax.text(x0+50, y0+5, "100 km", ha="center", va="bottom", fontsize=9)

    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    savefig(fig, "report_spatial_mae_2024.png")


def make_elevation_bins():
    df = pd.read_csv(RESULTS / "cell_error_2024.csv")
    bins = [0, 500, 1000, 1500, 2000, 2500, 3000, 4000]
    labels = ["<500", "500–1k", "1–1.5k", "1.5–2k", "2–2.5k", "2.5–3k", ">3k"]
    df["group"] = pd.cut(df["elevation_m"], bins=bins, labels=labels, include_lowest=True)
    stats = df.groupby("group", observed=True)["MAE_C"].agg(["mean", "count"])

    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    x = np.arange(len(stats))
    ax.plot(x, stats["mean"].values, marker="o", linewidth=2.2)
    ticklabels = [f"{lab}\n(n={int(n)})" for lab, n in zip(stats.index, stats["count"])]
    ax.set_xticks(x)
    ax.set_xticklabels(ticklabels, fontsize=9)
    ax.set_ylabel("Mean MAE (°C)", fontsize=11)
    ax.set_xlabel("Elevation (m)", fontsize=11)
    ax.set_ylim(1.30, 1.80)
    ax.grid(axis="y", alpha=0.22)
    ax.tick_params(axis="y", labelsize=9)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    savefig(fig, "report_elevation_bins_2024.png")


def make_tigge_daily():
    df = pd.read_csv(RESULTS / "tigge_daily_mae.csv")
    pivot = df.pivot(index="date", columns="model", values="MAE_C")
    x = np.arange(len(pivot))

    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    for model in ["Our ML model", "ECMWF TIGGE", "Persistence"]:
        ax.plot(x, pivot[model].values, marker="o", linewidth=2, markersize=4.5, label=model)

    for pos in [7, 14, 21]:
        ax.axvline(pos - 0.5, linewidth=1, alpha=0.2)

    ax.set_ylabel("Daily MAE (°C)", fontsize=11)
    ax.set_xticks([3, 10, 17, 24])
    ax.set_xticklabels(["Jan 15–21", "Apr 15–21", "Jul 1–7", "Oct 15–21"], fontsize=10)
    ax.tick_params(axis="y", labelsize=9)
    ax.grid(axis="y", alpha=0.20)
    ax.legend(loc="upper right", fontsize=9.5, frameon=False)

    # Label the three large ML misses with offset callouts to avoid crossing the lines.
    callouts = {
        "2024-01-17": (-0.85, 0.75),
        "2024-01-19": (-0.35, 0.65),
        "2024-04-16": (0.55, 0.75),
    }
    for d, (dx, dy) in callouts.items():
        idx = list(pivot.index).index(d)
        y = pivot.loc[d, "Our ML model"]
        ax.annotate(
            pd.Timestamp(d).strftime("%d %b"),
            xy=(idx, y),
            xytext=(idx+dx, y+dy),
            textcoords="data",
            ha="center", va="center", fontsize=9,
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", alpha=0.9),
            arrowprops=dict(arrowstyle="-", lw=0.8),
        )

    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    savefig(fig, "report_tigge_daily_error.png")


if __name__ == "__main__":
    FIGURES.mkdir(exist_ok=True)
    make_workflow()
    make_model_comparison()
    make_spatial_map()
    make_elevation_bins()
    make_tigge_daily()
