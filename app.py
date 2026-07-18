"""
JUMO laser trimming — NC decision support.

Run:
    pip install streamlit pandas numpy scipy matplotlib
    set DEMO_DATA_DIR=Outputs/r0        (Windows: $env:DEMO_DATA_DIR = "Outputs/r0")
    streamlit run app.py

Reads the tables produced by src/r0/ (07_yield_lookup.py, 05_nc_star.py, 04_shift_model.py).
"""
import os

try:
    from dotenv import load_dotenv          # reads NEON_DATABASE_URL from .env if present
    load_dotenv()
except Exception:
    pass

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from scipy.stats import norm

st.set_page_config(page_title="JUMO, Choosing NC so that the Resistance will land in Nominal!", page_icon="🎯", layout="wide")

DATA_DIR = os.environ.get("DEMO_DATA_DIR", "Outputs/r0")
NEON_URL = os.environ.get("NEON_DATABASE_URL", "")
TOL = 0.1                      # F0.1 tolerance: ±0.1 % of nominal

INK = "#1b2733"
BLUE = ["#0d2b45", "#1f4e79", "#2e6da4", "#4a90c2", "#7fb3d8", "#b3d1e8", "#dbeaf5"]

st.markdown(f"""
<style>
  .block-container {{ padding-top: 2rem; max-width: 1150px; }}
  h1, h2, h3 {{ color: {INK}; }}
  .hero {{ background: linear-gradient(120deg, #0d2b45 0%, #2e6da4 100%);
           padding: 1.3rem 1.6rem; border-radius: 14px; color:#fff; margin-bottom: 1.2rem; }}
  .hero h1 {{ color:#fff; margin:0; font-size:1.6rem; }}
  .hero p  {{ color:#d7e6f4; margin:.4rem 0 0; font-size:.95rem; max-width: 62rem; }}
  .muted {{ color:#66707a; font-size:.85rem; }}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
  <h1>Choosing the NC so the sensor lands on its nominal resistance</h1>
  <p>Every sensor has to reach Selektion within 0.1 % of its nominal resistance, and the NC is the one lever for it: the NC decides where the laser aims. The catch is that it must be set before the screen-printing pastes go on and those pastes move the resistance one last time, by an amount that stays remarkably consistent for each product. So a batch lands where it was aimed, plus that shift. Measure the shift, aim against it, and the batch lands on nominal.</p>
</div>
""", unsafe_allow_html=True)


# ----------------------------------------------------------------- data
# Tables live in Neon (published by src/load_to_neon.py). If the database is not
# reachable, the same tables are read from the CSVs that DVC produced, so the demo
# still runs offline. Which source was used is shown at the bottom of the page.
@st.cache_resource
def _engine():
    if not NEON_URL:
        return None
    try:
        from sqlalchemy import create_engine
        eng = create_engine(NEON_URL, pool_pre_ping=True)
        with eng.connect():
            pass
        return eng
    except Exception:
        return None


@st.cache_data(ttl=300)
def read_table(table, csv_name, parse_dates=None):
    """Neon first, CSV fallback. Returns (dataframe, source_label)."""
    eng = _engine()
    if eng is not None:
        try:
            df = pd.read_sql(f'SELECT * FROM {table}', eng)
            if len(df):
                if parse_dates:
                    for c in parse_dates:
                        if c in df.columns:
                            df[c] = pd.to_datetime(df[c], errors="coerce")
                return df, "Neon database"
        except Exception:
            pass
    p = os.path.join(DATA_DIR, csv_name)
    if os.path.exists(p):
        return pd.read_csv(p, parse_dates=parse_dates or []), f"local file ({csv_name})"
    return None, "not found"


def load_lookup():
    return read_table("nc_yield_lookup", "nc_yield_lookup.csv")


def load_metrics():
    return read_table("shift_model_metrics", "shift_model_metrics.csv")


def load_orders(fam):
    return read_table(f"shift_{fam.lower()}", f"shift_{fam}.csv", parse_dates=["fin"])


def yield_at(nc, slope, e_shift, sd):
    """Share of a batch expected inside ±0.1 % of nominal, if this NC is set."""
    if not np.isfinite(sd) or sd <= 0:
        return np.nan
    mu = slope * nc + e_shift
    return float(norm.cdf((TOL - mu) / sd) - norm.cdf((-TOL - mu) / sd))


LK, LK_SRC = load_lookup()
if LK is None or len(LK) == 0:
    st.error(f"No tables found in `{DATA_DIR}`. Run `python src/r0/07_yield_lookup.py "
             f"--in-dir Outputs/r0 --out-dir Outputs/r0`, then point DEMO_DATA_DIR at it.")
    st.stop()

# ----------------------------------------------------------------- pick a product
st.markdown("#### Pick the product")
c1, c2, c3, c4 = st.columns(4)
with c1:
    fam = st.selectbox("Sensor family", sorted(LK.family.unique()))
f1 = LK[LK.family == fam]
with c2:
    nom = st.selectbox("Nominal resistance (Ω)", sorted(f1.nominal.unique()),
                       format_func=lambda v: f"{int(v)} Ω")
f2 = f1[f1.nominal == nom]
with c3:
    rule = st.selectbox("Trim step that decides", sorted(f2.rule.unique()),
                        help="NT/NM this part gets a second, fine trim, and that is the trim "
                             "that matters; the first pass is only coarse. NM and T there is no "
                             "second trim, so the first NC is the one that counts.")
f3 = f2[f2.rule == rule]
with c4:
    cfg = st.selectbox("Configuration", sorted(f3.config.unique()))
row = f3[f3.config == cfg].iloc[0]

if row.method != "model":
    st.warning(f"**{cfg} has only {int(row.orders_cell)} orders behind it.** The NC below is a "
               f"reasonable starting value taken from those orders, not a validated "
               f"recommendation. It should be reviewed once {row.training_trigger.split('when ')[-1]}.")

st.divider()

# ================================================================= 1. the calculator
st.markdown("### What R0 yield do I get if I set this NC?")
st.caption("Drag the NC and watch where the batch lands. The curve is the whole answer: the NC "
           "moves the batch's average, and the tolerance band decides how much of it passes.")

lo = float(min(row.nc_observed_min, row.nc_star, 0.0)) - 0.15
hi = float(max(row.nc_observed_max, row.nc_star, 0.0)) + 0.15
nc_pick = st.slider("NC to set", min_value=round(lo, 2), max_value=round(hi, 2),
                    value=float(round(row.nc_star, 3)), step=0.005)

y_pick = yield_at(nc_pick, row.slope, row.expected_shift, row.sd_predictive)
y_star = yield_at(row.nc_star, row.slope, row.expected_shift, row.sd_predictive)
y_op = yield_at(row.nc_operator_mean, row.slope, row.expected_shift, row.sd_predictive)
y_zero = yield_at(0.0, row.slope, row.expected_shift, row.sd_predictive)
centre = row.slope * nc_pick + row.expected_shift

m1, m2, m3, m4 = st.columns(4)
m1.metric(f"Your NC · {nc_pick:+.3f}", f"{y_pick*100:.2f} %",
          delta=f"{(y_pick - y_star)*100:+.2f} pp vs the recommendation")
m2.metric(f"Recommended · {row.nc_star:+.3f}", f"{y_star*100:.2f} %")
m3.metric(f"Usual practice · {row.nc_operator_mean:+.3f}", f"{y_op*100:.2f} %")
m4.metric("No correction · 0.000", f"{y_zero*100:.2f} %")

st.caption(
    f"At NC = {nc_pick:+.3f} this batch's average lands **{centre:+.4f} %** from nominal, and "
    f"individual sensors spread around that by **{row.sd_predictive:.4f} %**. That spread is two "
    f"things added together: sensors differ within a batch ({row.sd_within:.4f} %), and the paste "
    f"shift itself differs from batch to batch ({row.shift_sd:.4f} %). The second part matters "
    f"because when you set the NC, this batch's paste has not happened yet. Anything landing "
    f"within ±{TOL} % of nominal passes as F0.1. Built from {int(row.orders_config)} past orders "
    f"of {cfg}.")

xs = np.linspace(lo, hi, 240)
ys = [yield_at(x, row.slope, row.expected_shift, row.sd_predictive) * 100 for x in xs]
fig, ax = plt.subplots(figsize=(7.4, 3.1))
ax.plot(xs, ys, color=BLUE[1], lw=2)
ax.axvline(nc_pick, color=BLUE[0], lw=1.3, label=f"your NC {nc_pick:+.3f}")
ax.axvline(row.nc_star, color=BLUE[3], ls="--", lw=1.2, label=f"recommended {row.nc_star:+.3f}")
ax.axvline(row.nc_operator_mean, color=BLUE[4], ls=":", lw=1.4,
           label=f"usual practice {row.nc_operator_mean:+.3f}")
ax.axvline(0.0, color="#c9c9c9", ls="-.", lw=1.0, label="no correction")
ax.scatter([nc_pick], [y_pick * 100], color=BLUE[0], zorder=5, s=45)
ax.set_xlabel("NC (%)"); ax.set_ylabel("share of batch inside ±0.1 % (%)")
ax.set_ylim(-2, 102)
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)
ax.legend(fontsize=7, frameon=False, loc="lower center", ncol=4)
ax.grid(alpha=.25, lw=.5)
st.pyplot(fig, use_container_width=True)

st.divider()

# ================================================================= 2. live recommendation
st.markdown("### Live recommendation for the next batch")
st.caption("The shift drifts slowly, so the batch you just finished is usually the best clue "
           "about the one you are about to start. Enter what the last batch actually came out "
           "at, and this updates the NC accordingly.")

met, _ = load_metrics()
est = "group mean"
if met is not None:
    hit = met[(met.family == fam) & (met.nominal == nom) & (met.rule == rule)]
    if len(hit) and isinstance(hit.iloc[0].get("model"), str):
        est = hit.iloc[0]["model"]

lcol, rcol = st.columns([1, 1.35], gap="large")
with lcol:
    use_last = st.checkbox("I know how the last batch turned out", value=False)
    last_dev = st.number_input(
        "Last batch's measured deviation from nominal at Selektion (%)",
        value=0.0, step=0.005, format="%.4f", disabled=not use_last,
        help="Positive means it came out above nominal. Leave unticked to use this "
             "configuration's long-run average instead.")
    last_nc = st.number_input("NC that was set on that batch", value=float(row.nc_operator_mean),
                              step=0.005, format="%.4f", disabled=not use_last)

if use_last:
    last_shift = last_dev - row.slope * last_nc
    e_shift_live = last_shift
    basis = (f"the last batch's own shift ({last_shift:+.4f} %), recovered from what you entered: "
             f"it landed at {last_dev:+.4f} % having been aimed at {row.slope*last_nc:+.4f} %")
else:
    e_shift_live = row.expected_shift
    basis = f"this configuration's long-run average shift ({row.expected_shift:+.4f} %)"

nc_live = -e_shift_live / row.slope
y_live = yield_at(nc_live, row.slope, row.expected_shift, row.sd_predictive)

with rcol:
    a, b = st.columns(2)
    a.metric("NC to set on the next batch", f"{nc_live:+.4f}")
    b.metric("Expected yield", f"{y_live*100:.2f} %" if np.isfinite(y_live) else "—")
    st.caption(f"Based on {basis}. "
               + (f"For this product the last batch is the most reliable guide we tested, so the "
                  f"recommendation follows it directly."
                  if est == "persistence" else
                  f"For this product the best estimate we tested is **{est}**, so the "
                  f"recommendation leans on that rather than on the last batch alone."))
    if abs(nc_live) > max(abs(row.nc_observed_min), abs(row.nc_observed_max)):
        st.warning("This NC is outside the range ever used on this product "
                   f"({row.nc_observed_min:+.3f} to {row.nc_observed_max:+.3f}). Treat it as a "
                   "trial worth supervising, not a routine setting.")

st.divider()

# ================================================================= 3. every configuration
st.markdown(f"### Recommended NC for every {fam} configuration")
st.caption("Same calculation, applied across the family. 'Shift' is what the pastes do; the "
           "recommended NC is simply its opposite.")

show = f1.copy()
show["Nominal"] = show.nominal.astype(int).astype(str) + " Ω"
show["Shift (%)"] = show.expected_shift.map("{:+.4f}".format)
show["Recommended NC"] = show.nc_star.map("{:+.4f}".format)
show["Yield at recommended"] = show.yield_at_nc_star_predictive_pct.map("{:.2f} %".format)
show["Usual NC"] = show.nc_operator_mean.map("{:+.4f}".format)
show["Yield as-is"] = show.yield_at_operator_nc_predictive_pct.map("{:.2f} %".format)
show["Yield with no correction"] = show.yield_at_nc0_predictive_pct.map("{:.2f} %".format)
show["Basis"] = np.where(show.method == "model", show.orders_config.astype(int).astype(str)
                         + " orders", show.orders_config.astype(int).astype(str)
                         + " orders — provisional")
cols = ["config", "Nominal", "rule", "Basis", "Shift (%)", "Recommended NC",
        "Yield at recommended", "Usual NC", "Yield as-is", "Yield with no correction"]
st.dataframe(show[cols].rename(columns={"config": "Configuration", "rule": "Trim step"}),
             use_container_width=True, hide_index=True)

st.divider()

st.markdown("### How much of this is measured, and how much is estimated")

d, ORD_SRC = load_orders(fam)
g1, g2 = st.columns([1.25, 1], gap="large")

with g1:
    if d is None or not len(d):
        st.info(f"The per-order table for {fam} is not available ({ORD_SRC}). Publish it with "
                f"`python src/load_to_neon.py`, or point DEMO_DATA_DIR at `Outputs/r0`.")
    else:
        cell = d[(d.nominal == nom) & (d.rule == rule)]
        if len(cell) > 3:
            fig, ax = plt.subplots(figsize=(6.2, 3.0))
            ax.scatter(cell.nc, cell.ft_dev, s=14, alpha=.65, color=BLUE[2], edgecolor="none")
            lim = [min(cell.nc.min(), cell.ft_dev.min()), max(cell.nc.max(), cell.ft_dev.max())]
            ax.plot(lim, lim, color=BLUE[0], ls="--", lw=1)
            r = cell.nc.corr(cell.ft_dev)
            ax.set_xlabel("NC set (%)"); ax.set_ylabel("where the laser actually left it (%)")
            ax.set_title(f"The laser does what the NC asks correlation {r:+.3f}", fontsize=9)
            for s in ["top", "right"]:
                ax.spines[s].set_visible(False)
            ax.grid(alpha=.25, lw=.5)
            st.pyplot(fig, use_container_width=True)
            st.caption(f"{len(cell)} orders · source: {ORD_SRC}")
        else:
            st.info(f"Only {len(cell)} orders for this combination too few to plot.")

with g2:
    # What the NC is worth here, and what limits the rest -- both computed, never asserted.
    gain_pp = (y_star - y_zero) * 100
    ceiling = y_star * 100
    spread_term = ("the paste shift differing from batch to batch"
                   if row.shift_sd > row.sd_within
                   else "sensors differing within a single batch")
    spread_val = max(row.shift_sd, row.sd_within)
    st.markdown("**What we are confident about**")
    st.markdown(
        f"The NC moves the trim target almost exactly one-for-one. That part is measurement, "
        f"not modelling.\n"
        f"{cfg} has a shift of **{row.expected_shift:+.4f} %**, averaged over "
        f"{int(row.orders_config)} orders.\n"
        f"Left uncorrected, that shift alone would cost this configuration real yield: "
        f"**{y_zero*100:.1f} %** of the batch would pass at NC = 0, against "
        f"**{ceiling:.1f} %** at the recommended NC the NC is worth **{gain_pp:+.1f} "
        f"percentage points** here.")
    st.markdown("**What is an estimate**")
    st.markdown(
        f"The NC can move where the batch is centred, but not how widely it spreads. The larger "
        f"part of that spread is **{spread_term}** (±{spread_val:.4f} %), which is why even a "
        f"perfect NC tops out near **{ceiling:.1f} %** for this configuration.\n"
        f"We cannot see a batch's paste before it happens, so the shift used here is this "
        f"configuration's history, not a forecast of this particular batch.\n"
        f"Yields are expectations for a batch, not promises for any single sensor. Selektion "
        f"reports only an average and a spread, so a normal distribution is assumed.")
    if met is not None:
        hit = met[(met.family == fam) & (met.nominal == nom) & (met.rule == rule)]
        if len(hit) and pd.notna(hit.iloc[0].get("test_r2")):
            h = hit.iloc[0]
            fitted = bool(h.get("is_fitted_model", False))
            st.markdown(
                f"Estimating the next batch's shift: **{h['model']}**, tested on "
                f"{int(h['n_test'])} orders it never saw (R² {h['test_r2']:+.3f})."
                + ("" if fitted else " This is a plain formula with nothing fitted to the data, "
                                    "so there is nothing for it to memorise."))

st.divider()

st.divider()
st.caption(f"Tables read from: **{LK_SRC}**. Published by `python src/load_to_neon.py`; "
           f"regenerated by `dvc repro r0_07_yield_lookup`.")