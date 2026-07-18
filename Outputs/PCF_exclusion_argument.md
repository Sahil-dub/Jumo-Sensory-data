# PCF: Treatment Decision — from Documented Exclusion to Fixed Value + Trigger

_Per the project guidance: "If you can give a good argument why making a (ML) model is
not right/possible/feasible — then make the argument and don't make a model for
something you are not convinced of." And: "There should be some sort of model/prediction
for every sensor type. … e.g. if you leave some NCTr on a fixed value until you have
enough data … This would then have to include some method to get to the fixed value and
some sort of MLOps process to trigger the training of a model."_

This note records the **full decision history** for PCF, including the position we later
revised. We document the revision rather than delete it: changing a decision when new
evidence arrives — and saying so — is part of the trustworthiness argument.

## Stage 1 — the original exclusion argument (canonical-table view)

Measured on the canonical modelling table (`modeling_table_flagged.csv`), which joins
per-substrate process data:

| Fact | Value |
|---|---|
| PCF substrates | 48 |
| PCF production orders | 4 |
| PCF configurations | 2 |
| `target_nctr` populated | 97.9 % |
| `outcome_r0_selektion` populated | 0.0 % |
| `r0_n_avg` / `r0_s_avg` populated | 0.0 % |
| `r0_w_avg` populated | 4.2 % (2 substrates) |

On this view, every modelling route failed: a supervised outcome model has no labels; a
direct NC model cannot be validated with 4 orders; and a fixed value **appeared**
unverifiable, because no selection outcome seemed to exist to check it against. PCF was
therefore excluded, with orders routed to the operator.

**That argument was correct for the table it was computed on.** It was not the last word.

## Stage 2 — what changed: the FA bridge to Selektion

The prescriptive optimiser works directly on the raw tables and joins
`Laser → Substrate → Fertigungsauftrag → Selektion` via the FA order number. On that
chain, **3 PCF production orders do reach Selektion with a populated outcome** — the
`R0_KEL_N` columns (the only populated KEL variant for PCF):

| Configuration | Orders on the chain | Outcome column |
|---|---:|---|
| 1.1302.5 (665871) | 2 | `R0_KEL_N_AVG` / `_STD` |
| 1.1302.10 (674272) | 1 | `R0_KEL_N_AVG` / `_STD` |

The canonical table's type-aware outcome definition (PCA→`r0_n_avg`, PCS→`r0_s_avg`)
had no PCF rule, so these KEL_N values were not surfaced there. Both statements are
true on their own view; the FA-bridge view is the relevant one for the prescriptive task.

## Stage 3 — the current treatment: provisional fixed NC + MLOps trigger

With outcomes now available (barely), the professor's fixed-value pattern applies and is
**preferable to exclusion**, because it gives PCF a treatment while remaining honest
about the evidence base:

- **Method for the fixed value:** median NC of the observed orders, per configuration
  (robust to outliers; consistent with the PCKL method).
- **Values:** 1.1302.5 → fixed NC −0.2958 (2 orders); 1.1302.10 → −0.28 (1 order).
  Expected F0.1 yield under the Gaussian selection distribution: 0.713 / 0.666.
- **Status: provisional.** Three orders is not validation; it is the best available
  starting point, exactly the "fixed value until you have enough data" case.
- **MLOps trigger:** train a per-config model when **≥ 15 orders reach Selektion**
  (same threshold rationale as PCKL: below ~15 orders, FA-grouped validation is
  unstable — observed repeatedly in this project).

Artefact: `Outputs/models/nc_fixed_PCF.csv` (produced by `src/nc_optimizer.py`).

## Summary

PCF was first excluded on evidence (no outcome labels visible in the canonical table);
the FA bridge then surfaced 3 orders with `R0_KEL_N` outcomes; the treatment was
accordingly upgraded to the professor's fixed-value-plus-trigger pattern, explicitly
flagged provisional. The exclusion argument was not wrong — it was superseded by better
data lineage, and this note preserves both stages deliberately.