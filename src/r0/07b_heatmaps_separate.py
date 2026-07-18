"""Separate per-family correlation heat maps (one figure each), so no panels overlap.

Run: python src/r0/07b_heatmaps_separate.py --in-dir Outputs/r0 --fig-dir Outputs/r0/figures
Produces: eda_q8_corr_PCA.png, eda_q8_corr_PCS.png, eda_q8_corr_PCKL.png
"""
import argparse, os, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE = ["#0d2b45", "#1f4e79", "#2e6da4", "#4a90c2", "#7fb3d8", "#b3d1e8", "#dbeaf5"]
plt.rcParams.update({"font.size": 11})

LABEL = {"shift": "shift (TARGET)", "sel_dev": "achieved dev", "ft_dev": "trimmed dev",
         "nc": "NC (settable)", "prev_shift": "prev batch shift", "prev_nc": "prev NC",
         "prev_sel_dev": "prev achieved dev", "roll3_shift": "roll-3 shift",
         "days_since_prev": "days since prev", "pt_headroom": "PT headroom",
         "r0_pt_first": "PT resistance", "sw": "sheet resistance", "sd_film": "film thickness",
         "is_fhr": "machine FHR", "n_substrates": "substrates", "ds1_visk": "DS1 viscosity",
         "ds1_temp": "DS1 temp", "ds1_lf": "DS1 humidity", "sel_sd_devpct": "selection spread"}
CONTEXT = ["shift", "sel_dev", "ft_dev"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", default="Outputs/r0")
    ap.add_argument("--fig-dir", default="Outputs/r0/figures")
    a = ap.parse_args()
    os.makedirs(a.fig_dir, exist_ok=True)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
        "bl", [BLUE[0], BLUE[3], "#ffffff", BLUE[3], BLUE[0]])

    for fam in ["PCA", "PCS", "PCKL"]:
        p = f"{a.in_dir}/shift_{fam}.csv"
        if not os.path.exists(p):
            continue
        d = pd.read_csv(p)
        spec = d.feature_spec.iloc[0].split(",")
        use = CONTEXT + [c for c in spec if c in d.columns]
        use = [c for c in dict.fromkeys(use)
               if pd.to_numeric(d[c], errors="coerce").notna().sum() >= 3
               and pd.to_numeric(d[c], errors="coerce").nunique() > 1]
        X = d[use].apply(pd.to_numeric, errors="coerce")
        M = X.corr()

        # one figure, sized to the number of variables so cells are square and roomy
        n = len(use)
        sz = max(7, 0.62 * n + 3)
        fig, ax = plt.subplots(figsize=(sz, sz * 0.92))
        im = ax.imshow(M.values, cmap=cmap, vmin=-1, vmax=1)
        lab = []
        for c in use:
            fill = X[c].notna().mean()
            tag = "[M] " if c in spec else ""
            lab.append(f"{tag}{LABEL.get(c, c)}  ({fill*100:.0f}%)")
        ax.set_xticks(range(n)); ax.set_xticklabels(lab, rotation=45, ha="right", fontsize=10)
        ax.set_yticks(range(n)); ax.set_yticklabels(lab, fontsize=10)
        for i in range(n):
            for j in range(n):
                v = M.values[i, j]
                if np.isfinite(v):
                    ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=9,
                            color="white" if abs(v) > 0.55 else "#22303c")
        ax.set_title(f"{fam}  -  correlation of model features with the shift\n"
                     f"n={len(d)} orders   |   [M] = used by the model   |   (%) = fill rate",
                     fontsize=12, pad=14)
        ax.grid(False)
        fig.colorbar(im, ax=ax, shrink=0.8, label="Pearson r")
        fig.tight_layout()
        out = f"{a.fig_dir}/eda_q8_corr_{fam}.png"
        fig.savefig(out, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  wrote {out}  ({n} variables, {sz:.0f}in)")


if __name__ == "__main__":
    main()