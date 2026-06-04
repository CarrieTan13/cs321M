"""Generate publication figures from benchmark experiment CSVs.

Usage:
    python scripts/figures.py            # uses full-run CSVs if present, else quickstart
    python scripts/figures.py --quickstart
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from experiments.common import RESULTS_DIR, FIGURES_DIR

plt.rcParams.update({
    "figure.dpi": 130,
    "savefig.dpi": 200,
    "figure.figsize": (6.4, 4.2),
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "lines.linewidth": 2.0,
    "legend.frameon": False,
})


def _load(name: str, quickstart: bool) -> tuple[pd.DataFrame, str]:
    candidates = [f"{name}_quickstart"] if quickstart else [name, f"{name}_quickstart"]
    for c in candidates:
        path = RESULTS_DIR / f"{c}.csv"
        if path.exists() and path.stat().st_size > 0:
            return pd.read_csv(path), c
    raise FileNotFoundError(f"no CSV for {name}")


def _save(fig, name: str) -> None:
    out_png = FIGURES_DIR / f"{name}.png"
    out_pdf = FIGURES_DIR / f"{name}.pdf"
    fig.tight_layout()
    fig.savefig(out_png)
    fig.savefig(out_pdf)
    plt.close(fig)
    print(f"  -> {out_png.name} + .pdf")


def figure_e1(quickstart: bool) -> None:
    """E1: F1 vs prevalence for three VLM profiles."""
    df, src = _load("e1_f1_prevalence", quickstart)
    print(f"E1 from {src}: {len(df)} rows")
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    colors = {"high-recall-loose": "#1f77b4", "balanced": "#2ca02c",
              "high-precision-tight": "#d62728"}
    for vlm, sub in df.groupby("vlm"):
        sub = sub.sort_values("prevalence")
        label = f"{vlm} (R={sub['recall'].iloc[0]:.2f}, F={sub['fpr'].iloc[0]:.2f})"
        ax.plot(sub["prevalence"], sub["f1"],
                marker="o", markersize=3.5, color=colors.get(vlm, "k"),
                label=label)
    ax.set_xscale("log")
    ax.set_xlim(0.008, 1.0)
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("positive class prevalence π")
    ax.set_ylabel("F1")
    ax.axvline(0.05, color="gray", linestyle=":", alpha=0.6, label="lab-stream π ≈ 5%")
    ax.set_title("E1: F1 depends on prevalence even when (recall, FPR) are fixed")
    ax.legend(fontsize=8, loc="lower right")
    _save(fig, "fig_e1_f1_prevalence")


def figure_e2(quickstart: bool) -> None:
    """E2: F1 confounding vs SDT-IRT recovery on four archetypes."""
    df, src = _load("e2_f1_confound", quickstart)
    print(f"E2 from {src}: {len(df)} rows")
    agg = df.groupby("vlm").agg(
        emp_macro_f1=("emp_macro_f1", "mean"),
        irt_f1_deployment=("irt_f1_at_deployment", "mean"),
        recall_at_5fpr=("irt_recall_at_5fpr", "mean"),
        emp_recall=("emp_recall", "mean"),
        emp_fpr=("emp_fpr", "mean"),
    ).reset_index()
    order = ["eagle-aggressive", "eagle-cautious", "weak-aggressive", "weak-cautious"]
    agg = agg.set_index("vlm").reindex([n for n in order if n in agg["vlm"].values]).reset_index()

    palette = {"eagle-aggressive": "#1f77b4", "eagle-cautious": "#1f77b4",
               "weak-aggressive": "#d62728", "weak-cautious": "#d62728"}
    marker = {"eagle-aggressive": "o", "eagle-cautious": "s",
              "weak-aggressive": "o", "weak-cautious": "s"}

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.0))

    ax = axes[0]
    for _, r in agg.iterrows():
        ax.scatter(r["emp_fpr"], r["emp_recall"],
                   color=palette[r["vlm"]], marker=marker[r["vlm"]],
                   s=130, edgecolor="black", linewidth=1.0, label=r["vlm"])
    ax.axvline(0.05, color="green", linestyle=":", alpha=0.6, label="5% FPR target")
    ax.plot([0, 1], [0, 1], "--", color="gray", alpha=0.4)
    ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("global FPR"); ax.set_ylabel("macro recall")
    ax.set_title("(a) native operating point")
    ax.legend(fontsize=7, loc="lower right")

    ax = axes[1]
    x = np.arange(len(agg))
    bars = ax.bar(x, agg["emp_macro_f1"],
                  color=[palette[v] for v in agg["vlm"]],
                  edgecolor="black", linewidth=1.0)
    for i, v in enumerate(agg["vlm"]):
        if "cautious" in v:
            bars[i].set_hatch("//")
    ax.set_xticks(x)
    ax.set_xticklabels(agg["vlm"], rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("empirical macro-F1 (benchmark prevalence)")
    ax.set_title("(b) F1 confounds skill with criterion")

    ax = axes[2]
    bars = ax.bar(x, agg["recall_at_5fpr"],
                  color=[palette[v] for v in agg["vlm"]],
                  edgecolor="black", linewidth=1.0)
    for i, v in enumerate(agg["vlm"]):
        if "cautious" in v:
            bars[i].set_hatch("//")
    ax.set_xticks(x)
    ax.set_xticklabels(agg["vlm"], rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("SDT-IRT recall @ 5% FPR (counterfactual)")
    ax.set_title("(c) headline equates same-skill VLMs")
    ax.set_ylim(0, max(0.25, agg["recall_at_5fpr"].max() * 1.3))

    fig.suptitle("E2: F1 vs SDT-IRT on the same VLMs", y=1.02)
    _save(fig, "fig_e2_f1_confound")


def figure_e3(quickstart: bool) -> None:
    """E3: Sample-size planning -- SE heatmaps for recall and FPR."""
    df, src = _load("e3_sample_size", quickstart)
    print(f"E3 from {src}: {len(df)} rows")
    recall_pivot = df.pivot(index="n_single_per_subtype", columns="n_clean", values="recall_se")
    fpr_pivot = df.pivot(index="n_single_per_subtype", columns="n_clean", values="fpr_se")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0))
    for ax, p, title in zip(axes, [recall_pivot, fpr_pivot],
                            ["recall SE (per-VLM mean)", "clean FPR SE"]):
        im = ax.imshow(p.values, cmap="viridis_r", aspect="auto")
        ax.set_xticks(range(len(p.columns)))
        ax.set_xticklabels(p.columns)
        ax.set_yticks(range(len(p.index)))
        ax.set_yticklabels(p.index)
        ax.set_xlabel("n_clean")
        ax.set_ylabel("n_single per subtype")
        ax.set_title(title)
        for i in range(p.shape[0]):
            for j in range(p.shape[1]):
                v = p.values[i, j]
                col = "white" if v > p.values.mean() else "black"
                ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=8, color=col)
        fig.colorbar(im, ax=ax, shrink=0.8)
    fig.suptitle("E3: empirical SE scaling with benchmark budget (response-noise only)", y=1.02)
    _save(fig, "fig_e3_sample_size")


def figure_e4(quickstart: bool) -> None:
    """E4: Cascade-detection power vs C-stratum size."""
    df, src = _load("e4_cascade_power", quickstart)
    print(f"E4 from {src}: {len(df)} rows")
    summary = df.groupby("n_multi").agg(
        tau_mean=("cascade_tau", "mean"),
        tau_sd=("cascade_tau", "std"),
        post_sd_mean=("cascade_post_sd", "mean"),
    ).reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0))
    ax = axes[0]
    ax.errorbar(summary["n_multi"], summary["tau_mean"],
                yerr=summary["tau_sd"].fillna(0), marker="o", color="C0", linewidth=2)
    ax.axhline(0.8, color="gray", linestyle=":", alpha=0.7, label="τ = 0.8 target")
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel("number of multi-error items (C stratum)")
    ax.set_ylabel("Kendall's τ between true and estimated cascade")
    ax.set_title("(a) cascade ranking recovery")
    ax.legend(fontsize=8)
    ax = axes[1]
    ax.plot(summary["n_multi"], summary["post_sd_mean"],
            marker="s", color="C3", linewidth=2)
    ax.set_xlabel("number of multi-error items (C stratum)")
    ax.set_ylabel("posterior SD of cascade Δ_m")
    ax.set_title("(b) cascade posterior uncertainty")
    fig.suptitle("E4: power to detect cascade hallucination", y=1.02)
    _save(fig, "fig_e4_cascade_power")


def figure_e5(quickstart: bool) -> None:
    """E5: NIH ChestX-ray14 validation -- empirical F1 vs SDT-IRT recall@5%FPR.

    Left panel: per-model bars comparing empirical macro-F1 and SDT-IRT
    counterfactual recall at 5% FPR. Right panel: cascade Δ estimates;
    when true cascades are available (calibrated mode), plots them vs
    estimated; in real-prediction mode (no ground truth), plots a bar
    chart of estimated Δ per model.

    Prefers real-prediction CSVs (suffix '_real') if present, else falls
    back to calibrated CSVs.
    """
    # Prefer real-mode CSV if it exists
    candidates = []
    if quickstart:
        candidates += ["e5_chestxray_quickstart_real_summary", "e5_chestxray_quickstart_summary"]
    else:
        candidates += ["e5_chestxray_real_summary", "e5_chestxray_summary",
                       "e5_chestxray_quickstart_real_summary", "e5_chestxray_quickstart_summary"]
    path = None
    for c in candidates:
        p = RESULTS_DIR / f"{c}.csv"
        if p.exists():
            path = p
            break
    if path is None:
        raise FileNotFoundError(f"no E5 summary CSV found (tried: {candidates})")
    df = pd.read_csv(path)
    print(f"E5 from {path.name}: {len(df)} rows")
    has_truth = "true_cascade" in df.columns

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

    ax = axes[0]
    df_sorted = df.sort_values("emp_macro_f1", ascending=False).reset_index(drop=True)
    x = np.arange(len(df_sorted))
    w = 0.4
    ax.bar(x - w/2, df_sorted["emp_macro_f1"], w,
           label="empirical macro-F1 (benchmark prevalence)", color="#1f77b4",
           edgecolor="black", linewidth=0.5)
    ax.bar(x + w/2, df_sorted["irt_recall_at_5fpr"], w,
           label="SDT-IRT counterfactual recall @ 5% FPR",
           color="#d62728", edgecolor="black", linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(df_sorted["model"], rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("score")
    ax.set_title("(a) F1 vs SDT-IRT on real NIH ChestX-ray14")
    ax.legend(fontsize=8, loc="upper right")
    ax.set_ylim(0, 1.0)

    ax = axes[1]
    if has_truth:
        # Calibrated mode: scatter true vs estimated cascade
        ax.scatter(df["true_cascade"], df["est_cascade"], s=120, color="#d62728",
                   edgecolor="black", linewidth=1.0, zorder=3)
        for _, row in df.iterrows():
            ax.annotate(row["model"], (row["true_cascade"], row["est_cascade"]),
                        fontsize=7, xytext=(5, 3), textcoords="offset points")
        lim_lo = min(df["true_cascade"].min(), df["est_cascade"].min()) - 0.3
        lim_hi = max(df["true_cascade"].max(), df["est_cascade"].max()) + 0.3
        ax.plot([lim_lo, lim_hi], [lim_lo, lim_hi], "--", color="gray", alpha=0.5,
                label="identity")
        ax.set_xlabel(r"true cascade shift $\Delta_m$")
        ax.set_ylabel(r"SDT-IRT estimated $\hat{\Delta}_m$")
        ax.set_title(r"(b) cascade recovery on calibrated runs")
        ax.legend(fontsize=8, loc="upper left")
        ax.set_xlim(lim_lo, lim_hi)
        ax.set_ylim(lim_lo, lim_hi)
        ax.axhline(0, color="gray", linewidth=0.5)
        ax.axvline(0, color="gray", linewidth=0.5)
    else:
        # Real-prediction mode: bar chart of estimated cascade per model
        df_sorted_c = df.sort_values("est_cascade", ascending=False).reset_index(drop=True)
        x = np.arange(len(df_sorted_c))
        colors = ["#d62728" if v > 0.3 else ("#7f7f7f" if abs(v) <= 0.3 else "#1f77b4")
                  for v in df_sorted_c["est_cascade"]]
        ax.bar(x, df_sorted_c["est_cascade"], color=colors,
               edgecolor="black", linewidth=0.5)
        ax.axhline(0.3, color="red", linestyle=":", alpha=0.6,
                   label=r"cascade threshold $|\hat{\Delta}|>0.3$")
        ax.axhline(-0.3, color="red", linestyle=":", alpha=0.6)
        ax.axhline(0, color="gray", linewidth=0.5)
        ax.set_xticks(x)
        ax.set_xticklabels(df_sorted_c["model"], rotation=30, ha="right", fontsize=8)
        ax.set_ylabel(r"SDT-IRT estimated $\hat{\Delta}_m$")
        ax.set_title(r"(b) per-model cascade tendency (real predictions)")
        ax.legend(fontsize=8, loc="upper right")

    fig.suptitle("E5: SDT-IRT on the real NIH ChestX-ray14 label structure", y=1.02)
    _save(fig, "fig_e5_chestxray")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quickstart", action="store_true")
    parser.add_argument("--only", nargs="*", default=None)
    args = parser.parse_args()
    chosen = set(args.only or ["e1", "e2", "e3", "e4", "e5"])
    funcs = {"e1": figure_e1, "e2": figure_e2, "e3": figure_e3,
             "e4": figure_e4, "e5": figure_e5}
    for k in ("e1", "e2", "e3", "e4", "e5"):
        if k in chosen:
            try:
                funcs[k](args.quickstart)
            except FileNotFoundError as e:
                print(f"skipping {k}: {e}")


if __name__ == "__main__":
    main()
