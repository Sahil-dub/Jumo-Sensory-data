"""STEP 08 (analysis, not a pipeline stage) - EDA for the R0 / shift approach.

Run: python src/r0/07_eda.py --in-dir Outputs/r0 --fig-dir Outputs/r0/figures
"""
import argparse, os, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm

BLUE = ["#0d2b45", "#1f4e79", "#2e6da4", "#4a90c2", "#7fb3d8", "#b3d1e8", "#dbeaf5"]
plt.rcParams.update({"figure.dpi": 130, "font.size": 8, "axes.grid": True,
                     "grid.alpha": .25, "grid.linewidth": .5})


def clean(ax):
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)


def load(ind):
    fr = {}
    for fam in ["PCA", "PCS", "PCKL", "PCF"]:
        p = f"{ind}/shift_{fam}.csv"
        if os.path.exists(p):
            fr[fam] = pd.read_csv(p, parse_dates=["fin"])
    return fr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", default="Outputs/r0")
    ap.add_argument("--fig-dir", default="Outputs/r0/figures")
    a = ap.parse_args()
    os.makedirs(a.fig_dir, exist_ok=True)
    fr = load(a.in_dir)
    allc = pd.concat(fr.values(), ignore_index=True)
    if "fam" not in allc.columns and "family" in allc.columns:
        allc["fam"] = allc["family"]
    allc["cell"] = allc.fam + " @" + allc.nominal.astype(int).astype(str) + " " + allc.rule
    big = [c for c, d in allc.groupby("cell") if len(d) >= 15]
    print("=" * 78, "\nEDA on the R0/shift approach\n", "=" * 78)
    print(f"orders: {len(allc)} | cells: {allc.cell.nunique()} | cells >=15 orders: {len(big)}")

    # ---- Q1 mechanism -------------------------------------------------------
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.6), sharex=True, sharey=True)
    rows = []
    for ax, c in zip(axes.ravel(), big[:6]):
        d = allc[allc.cell == c]
        ax.scatter(d.nc, d.ft_dev, s=9, alpha=.6, color=BLUE[2], edgecolor="none")
        lim = [min(d.nc.min(), d.ft_dev.min()), max(d.nc.max(), d.ft_dev.max())]
        ax.plot(lim, lim, color=BLUE[0], lw=.9, ls="--", label="ft_dev = NC")
        r = d.nc.corr(d.ft_dev); sl = np.polyfit(d.nc, d.ft_dev, 1)[0]
        rows.append(dict(cell=c, n=len(d), corr=round(r, 3), slope=round(sl, 3)))
        ax.set_title(f"{c}  r={r:+.3f} slope={sl:.3f}", fontsize=7.5)
        clean(ax)
    fig.supxlabel("NC set (%)"); fig.supylabel("trimmed deviation from nominal (%)")
    fig.suptitle("Q1  The laser trims to nominal x (1 + NC/100)", fontsize=10)
    fig.tight_layout(); fig.savefig(f"{a.fig_dir}/eda_q1_mechanism.png"); plt.close(fig)
    print("\nQ1 mechanism (NC -> trimmed deviation):")
    print(pd.DataFrame(rows).to_string(index=False))

    # ---- Q2 shift by cell ---------------------------------------------------
    fig, ax = plt.subplots(figsize=(8.4, 3.6))
    cells = sorted(allc[allc.cell.isin(big)].cell.unique())
    data = [allc[allc.cell == c]["shift"].dropna() for c in cells]
    bp = ax.boxplot(data, labels=cells, patch_artist=True, widths=.6, showfliers=False)
    for i, b in enumerate(bp["boxes"]):
        b.set(facecolor=BLUE[4 if i % 2 else 3], edgecolor=BLUE[0], lw=.7)
    for w in bp["medians"]:
        w.set(color=BLUE[0], lw=1.2)
    ax.axhline(0, color=BLUE[0], lw=.8)
    ax.axhspan(-0.1, 0.1, color=BLUE[6], alpha=.5, zorder=0, label="F0.1 tolerance")
    ax.set_ylabel("screen-printing shift (%)"); ax.legend(fontsize=7, frameon=False)
    ax.set_title("Q2  The shift differs by nominal and trim rule  pooling them cancels it out", fontsize=9)
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right", fontsize=7)
    clean(ax); fig.tight_layout(); fig.savefig(f"{a.fig_dir}/eda_q2_shift_by_cell.png"); plt.close(fig)
    s = allc[allc.cell.isin(big)].groupby("cell")["shift"].agg(["count", "mean", "std"]).round(4)
    s["outside_F0.1"] = (s["mean"].abs() > 0.1)
    print("\nQ2 shift per cell (mean = what NC must cancel):")
    print(s.to_string())
    print(f"   pooled over everything: mean={allc['shift'].mean():+.4f} "
          f"(cells range {s['mean'].min():+.3f} .. {s['mean'].max():+.3f}) <- why pooling hides it")

    # ---- Q3 achieved centring ----------------------------------------------
    fig, ax = plt.subplots(figsize=(7.6, 3.2))
    for i, c in enumerate(cells):
        d = allc[allc.cell == c]
        ax.scatter([i] * len(d), d.sel_dev, s=8, alpha=.45, color=BLUE[2], edgecolor="none")
        ax.scatter([i], [d.sel_dev.mean()], s=42, color=BLUE[0], marker="D", zorder=5)
    ax.axhspan(-0.1, 0.1, color=BLUE[6], alpha=.55, zorder=0, label="F0.1 tolerance")
    ax.axhline(0, color=BLUE[0], lw=.8)
    ax.set_xticks(range(len(cells))); ax.set_xticklabels(cells, rotation=20, ha="right", fontsize=7)
    ax.set_ylabel("achieved deviation at Selektion (%)")
    ax.set_title("Q3  Operators already centre the process (diamonds = cell means)", fontsize=9)
    ax.legend(fontsize=7, frameon=False); clean(ax)
    fig.tight_layout(); fig.savefig(f"{a.fig_dir}/eda_q3_centring.png"); plt.close(fig)
    print("\nQ3 achieved centring (|mean sel_dev| vs tolerance 0.1):")
    print(allc[allc.cell.isin(big)].groupby("cell").sel_dev.agg(["mean", "std"]).round(4).to_string())

    # ---- Q4 what limits yield ----------------------------------------------
    rows = []
    for c in cells:
        d = allc[allc.cell == c]
        sw = d.sel_sd_devpct.median(); ss = d["shift"].std()
        rows.append(dict(cell=c, sd_within=round(sw, 4), shift_sd=round(ss, 4),
                         sd_total=round(np.sqrt(sw**2 + ss**2), 4),
                         dominant="batch-to-batch shift" if ss > sw else "within-order spread",
                         best_possible_yield_pct=round((norm.cdf(0.1 / np.sqrt(sw**2 + ss**2))
                                                        - norm.cdf(-0.1 / np.sqrt(sw**2 + ss**2))) * 100, 1)))
    V = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(7.6, 3.2))
    x = np.arange(len(V))
    ax.bar(x - .2, V.sd_within, .4, color=BLUE[4], label="within-order sensor spread", edgecolor=BLUE[0], lw=.5)
    ax.bar(x + .2, V.shift_sd, .4, color=BLUE[1], label="batch-to-batch shift variability", edgecolor=BLUE[0], lw=.5)
    ax.set_xticks(x); ax.set_xticklabels(V.cell, rotation=20, ha="right", fontsize=7)
    ax.set_ylabel("standard deviation (%)"); ax.legend(fontsize=7, frameon=False)
    ax.set_title("Q4  What limits the yield  the NC can move the mean, not these", fontsize=9)
    clean(ax); fig.tight_layout(); fig.savefig(f"{a.fig_dir}/eda_q4_variance.png"); plt.close(fig)
    print("\nQ4 yield limiters (ceiling = best possible even at a perfect NC):")
    print(V.to_string(index=False))

    # ---- Q5 is the shift chaseable -----------------------------------------
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.4))
    rows = []
    for ax, c in zip(axes.ravel(), big[:6]):
        d = allc[allc.cell == c].dropna(subset=["prev_shift", "shift"])
        ax.scatter(d.prev_shift, d["shift"], s=9, alpha=.6, color=BLUE[2], edgecolor="none")
        if len(d) > 3:
            r = d.prev_shift.corr(d["shift"])
            sl, ic = np.polyfit(d.prev_shift, d["shift"], 1)
            xs = np.linspace(d.prev_shift.min(), d.prev_shift.max(), 20)
            ax.plot(xs, sl * xs + ic, color=BLUE[0], lw=1.1)
            rows.append(dict(cell=c, n=len(d), autocorr=round(r, 3)))
            ax.set_title(f"{c}  autocorr={r:+.3f}", fontsize=7.5)
        clean(ax)
    fig.supxlabel("previous batch's shift (%)"); fig.supylabel("this batch's shift (%)")
    fig.suptitle("Q5  The shift IS chaseable once cells are not pooled", fontsize=10)
    fig.tight_layout(); fig.savefig(f"{a.fig_dir}/eda_q5_autocorr.png"); plt.close(fig)
    print("\nQ5 lag-1 autocorrelation of the shift:")
    print(pd.DataFrame(rows).to_string(index=False))

    # ---- Q6 drift over time -------------------------------------------------
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.2), sharey=True)
    for ax, c in zip(axes.ravel(), big[:6]):
        d = allc[allc.cell == c].sort_values("fin")
        ax.scatter(d.fin, d["shift"], s=8, alpha=.55, color=BLUE[2], edgecolor="none")
        ax.plot(d.fin, d["shift"].rolling(5, min_periods=1).mean(), color=BLUE[0], lw=1.1)
        ax.axvline(pd.Timestamp("2018-10-01"), color=BLUE[1], ls="--", lw=.9)
        ax.axhline(0, color="#999", lw=.6)
        ax.set_title(c, fontsize=7.5); clean(ax)
        plt.setp(ax.get_xticklabels(), rotation=30, ha="right", fontsize=6)
    fig.suptitle("Q6  Shift over time (rolling-5); dashed = Senvac->FHR machine change", fontsize=10)
    fig.supylabel("shift (%)")
    fig.tight_layout(); fig.savefig(f"{a.fig_dir}/eda_q6_drift.png"); plt.close(fig)
    pre = allc[allc.fin < "2018-10-01"]; post = allc[allc.fin >= "2018-10-01"]
    print(f"\nQ6 machine change: pre-Oct2018 n={len(pre)} shift mean={pre['shift'].mean():+.4f} "
          f"| post n={len(post)} shift mean={post['shift'].mean():+.4f}")

    # ---- Q7 yield curves ----------------------------------------------------
    L = pd.read_csv(f"{a.in_dir}/nc_yield_lookup.csv")
    fig, ax = plt.subplots(figsize=(7.6, 3.4))
    top = L[L.method == "model"].nlargest(5, "orders_config")
    for i, r in enumerate(top.itertuples()):
        xs = np.linspace(-0.45, 0.25, 200)
        ys = [(norm.cdf((0.1 - (r.slope * x + r.expected_shift)) / r.sd_predictive)
               - norm.cdf((-0.1 - (r.slope * x + r.expected_shift)) / r.sd_predictive)) * 100 for x in xs]
        ax.plot(xs, ys, color=BLUE[i % 5], lw=1.5, label=f"{r.family} {r.config} (n={r.orders_config})")
        ax.axvline(r.nc_star, color=BLUE[i % 5], ls=":", lw=.8)
    ax.axvline(0, color="#999", lw=.8, ls="-.")
    ax.set_xlabel("NC (%)"); ax.set_ylabel("expected F0.1 yield for next batch (%)")
    ax.set_title("Q7  What the NC buys (dotted = that config's NC*; dash-dot = NC 0)", fontsize=9)
    ax.legend(fontsize=6.5, frameon=False); clean(ax)
    fig.tight_layout(); fig.savefig(f"{a.fig_dir}/eda_q7_yield_curves.png"); plt.close(fig)
    V.to_csv(f"{a.in_dir}/eda_yield_limiters.csv", index=False)


if __name__ == "__main__":
    main()