"""Sensitivity of the hypoblast result to cell-labeling choices.

Plan (fixed before running):
  * Baseline: our notebook's labeling (Leiden resolution 0.3 on the eight identity
    stains of the control cells, cluster-naming cut-offs pluripotency 0.3, GATA4/SOX17 1.0,
    GATA3 1.0, then a 15-nearest-control-cell vote for every plate cell).
  * Change ONE choice at a time:
      - clustering resolution 0.1, 0.2, 0.5
      - GATA4/SOX17 cut-off 0.75, 1.25
      - pluripotency cut-off 0.15, 0.45
  * External reference: the course's chapter-08 rule (resolution 0.1, three types).
  * Readouts per well: hypoblast fraction, hypoblast + Epi-Hypo fraction, and the
    hypoblast cell COUNT (fraction x cells). Wells are the replicate unit.
  * Summary: treated vs DMSO at 60 and 84 h (when hypoblast exists in DMSO), as the
    difference in means and the share of treated/DMSO well pairs in which the treated
    well is lower after subtracting the DMSO mean at the same time. No new p-values.
  * Disagreement: per-cell label agreement with the baseline, and with the supplied CSV.

Reads the course data in place (local data/ folder if present, else Euler); writes only to this folder.
Run from the repository root:  python group_signaling_data/sensitivity/run_sensitivity.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
from sklearn.neighbors import NearestNeighbors

LOCAL = Path(__file__).resolve().parents[2] / "data"
DATA = LOCAL if LOCAL.exists() else Path("/cluster/project/mcsliberali/data_mcs_2026")
OUT = Path(__file__).resolve().parent
IDENTITY = ["Oct4", "Nanog", "Sox2", "GATA3", "GATA6", "PDGFRa", "GATA4", "SOX17"]
TREATMENTS = ["IGF", "Wortmannin", "MK-2206", "INK128", "PF-4708671",
              "UCL-TRO-1938", "Glucose", "MEM AA"]
CONDITIONS = ["DMSO", "PBS"] + TREATMENTS
KEYS = ["condition", "timepoint_h", "well"]

SETTINGS = pd.DataFrame([
    # name, rule, resolution, pluripotency cut, GATA4/SOX17 cut, GATA3 cut, what changes
    ("baseline",        "ours",   0.3, 0.30, 1.00, 1.0, "none (notebook labeling)"),
    ("resolution 0.1",  "ours",   0.1, 0.30, 1.00, 1.0, "clustering resolution"),
    ("resolution 0.2",  "ours",   0.2, 0.30, 1.00, 1.0, "clustering resolution"),
    ("resolution 0.5",  "ours",   0.5, 0.30, 1.00, 1.0, "clustering resolution"),
    ("GATA4/SOX17 0.75", "ours",  0.3, 0.30, 0.75, 1.0, "hypoblast marker cut-off"),
    ("GATA4/SOX17 1.25", "ours",  0.3, 0.30, 1.25, 1.0, "hypoblast marker cut-off"),
    ("pluripotency 0.15", "ours", 0.3, 0.15, 1.00, 1.0, "pluripotency cut-off"),
    ("pluripotency 0.45", "ours", 0.3, 0.45, 1.00, 1.0, "pluripotency cut-off"),
    ("course rule",     "course", 0.1, 0.30, 0.50, 0.3, "chapter 08 rule and labels"),
], columns=["setting", "rule", "resolution", "pluripotency_cut", "hypoblast_cut", "gata3_cut", "changed"])
SETTINGS["n_neighbors_graph"] = 20
SETTINGS["k_vote"] = 15


def name_ours(row, share, pluripotency_cut, hypoblast_cut, gata3_cut):
    """The notebook's cluster-naming rule; first match wins."""
    pluri = row[["Oct4", "Nanog", "Sox2"]].mean()
    if share < 0.005 or row[IDENTITY].min() < -3:
        return "artefact"
    if row.PDGFRa > 3 and row.GATA4 < 0.5 and row.GATA6 < 0.5:
        return "Other"
    if pluri > pluripotency_cut:
        if row.GATA4 > hypoblast_cut:
            return "Epi-Hypo"
        if row.GATA3 > gata3_cut:
            return "Epi-TE"
        return "Epiblast"
    if row.GATA4 > hypoblast_cut and row.SOX17 > hypoblast_cut:
        return "Hypoblast"
    if row.GATA3 > gata3_cut:
        return "TE-like"
    return "Other"


def name_course(row, share, pluripotency_cut, hypoblast_cut, gata3_cut):
    """Chapter 08: pluripotency mean > 0.3, then mean(GATA4, SOX17) > 0.5, then GATA3 > 0.3."""
    if share < 0.005:
        return "artefact"
    if row[["Oct4", "Nanog", "Sox2"]].mean() > pluripotency_cut:
        return "Epiblast"
    if row[["GATA4", "SOX17"]].mean() > hypoblast_cut:
        return "Hypoblast"
    if row["GATA3"] > gata3_cut:
        return "TE-like"
    return "Progenitors"


def vote(control_labels, nn_idx):
    """Majority label among the 15 nearest control cells (ties: alphabetically first,
    identical to sklearn's KNeighborsClassifier)."""
    classes = np.unique(control_labels)
    code = np.searchsorted(classes, control_labels)[nn_idx]
    counts = np.stack([(code == j).sum(1) for j in range(len(classes))], axis=1)
    return classes[counts.argmax(1)]


# 1. Control graph and clusters (chapter 07/08 settings).
controls = sc.read_h5ad(DATA / "mcs2026_controls.h5ad")
X = np.asarray(controls[:, IDENTITY].X)
controls.obsm["X_identity"] = X
sc.pp.neighbors(controls, n_neighbors=20, use_rep="X_identity", random_state=0)
clusters = {}
for resolution in sorted(SETTINGS.resolution.unique()):
    sc.tl.leiden(controls, resolution=resolution, key_added="cluster", flavor="igraph",
                 n_iterations=2, random_state=0)
    clusters[resolution] = controls.obs["cluster"].astype(str).values

# 2. The 15 nearest control cells of every plate cell in our ten conditions.
cells = sc.read_h5ad(DATA / "mcs2026_intensity.h5ad")
condition = cells.obs.condition.astype(str).replace({"Sapanisertib/INK128": "INK128"})
keep = condition.isin(CONDITIONS).values
meta = pd.DataFrame({"condition": condition.values[keep],
                     "timepoint_h": cells.obs.timepoint_h.astype(int).values[keep],
                     "well": cells.obs.well.astype(str).values[keep]})
nn_idx = NearestNeighbors(n_neighbors=15).fit(X).kneighbors(np.asarray(cells[keep][:, IDENTITY].X))[1]

# 3. Label, then summarise per well, for every setting.
labels, wells, names = {}, [], []
for s in SETTINGS.itertuples():
    namer = name_ours if s.rule == "ours" else name_course
    cuts = dict(pluripotency_cut=s.pluripotency_cut, hypoblast_cut=s.hypoblast_cut, gata3_cut=s.gata3_cut)
    cl = clusters[s.resolution]
    profile = pd.DataFrame(X, columns=IDENTITY).groupby(cl).mean()
    share = pd.Series(cl).value_counts(normalize=True)
    cluster_names = {k: namer(profile.loc[k], share[k], **cuts) for k in profile.index}
    names.append(profile.round(3).assign(share=share.round(4), name=pd.Series(cluster_names),
                                         setting=s.setting).rename_axis("cluster").reset_index())
    labels[s.setting] = vote(pd.Series(cl).map(cluster_names).astype(str).values, nn_idx)

    t = meta.assign(cell_type=labels[s.setting])
    t = t[t.cell_type != "artefact"]
    w = t.groupby(KEYS).size().rename("n_cells").to_frame()
    w = w.join(t.groupby(KEYS)["cell_type"].value_counts(normalize=True).unstack(fill_value=0))
    for col in ["Hypoblast", "Epi-Hypo"]:
        if col not in w:
            w[col] = 0.0
    w["hypoblast_fraction"] = w["Hypoblast"]
    w["hypoblast_or_epihypo_fraction"] = w["Hypoblast"] + w["Epi-Hypo"]
    w["hypoblast_count"] = (w["Hypoblast"] * w["n_cells"]).round().astype(int)
    wells.append(w[["n_cells", "hypoblast_fraction", "hypoblast_or_epihypo_fraction", "hypoblast_count"]]
                 .reset_index().assign(setting=s.setting))
wells = pd.concat(wells, ignore_index=True)

# 4. Treated vs DMSO at 60 and 84 h, per setting and readout.
rows = []
late = wells[wells.timepoint_h.isin([60, 84])]
for (setting, readout) in [(s, r) for s in SETTINGS.setting
                           for r in ["hypoblast_fraction", "hypoblast_or_epihypo_fraction", "hypoblast_count"]]:
    block = late[late.setting == setting]
    dmso_mean = block[block.condition == "DMSO"].groupby("timepoint_h")[readout].mean()
    centred = block[readout] - block.timepoint_h.map(dmso_mean)
    control = centred[block.condition == "DMSO"].to_numpy()
    for treatment in TREATMENTS:
        treated = centred[block.condition == treatment].to_numpy()
        pairs = (treated[:, None] < control[None, :]).mean() + 0.5 * (treated[:, None] == control[None, :]).mean()
        means = block[block.condition.isin(["DMSO", treatment])].groupby(["condition", "timepoint_h"])[readout].mean()
        scale = 100 if readout.endswith("fraction") else 1
        rows.append({"setting": setting, "readout": readout, "treatment": treatment,
                     "DMSO_60h": scale * means["DMSO", 60], "treated_60h": scale * means[treatment, 60],
                     "DMSO_84h": scale * means["DMSO", 84], "treated_84h": scale * means[treatment, 84],
                     "difference_60_84h": scale * treated.mean(),
                     "treated_lower_in_pairs": pairs, "n_treated_wells": len(treated), "n_dmso_wells": len(control)})
summary = pd.DataFrame(rows)

# 5. Disagreement with the baseline, per cell (all plate cells in our ten conditions).
base = labels["baseline"]
agreement = []
for setting, lab in labels.items():
    same_hypo = (lab == "Hypoblast") & (base == "Hypoblast")
    agreement.append({
        "setting": setting,
        "cells_same_label_as_baseline": (lab == base).mean() if setting != "course rule" else np.nan,
        "baseline_hypoblast_cells_still_hypoblast": same_hypo.sum() / (base == "Hypoblast").sum(),
        "hypoblast_cells_also_baseline_hypoblast": same_hypo.sum() / max((lab == "Hypoblast").sum(), 1),
        "hypoblast_cells_total": int((lab == "Hypoblast").sum()),
    })
agreement = pd.DataFrame(agreement)

# Where do the baseline labels go under the course rule? (checks the methods text)
crosstab = pd.crosstab(pd.Series(base, name="baseline"), pd.Series(labels["course rule"], name="course rule"),
                       normalize="index").round(3)

# Rerun check: does the baseline reproduce the supplied CSV?
supplied = pd.read_csv(OUT.parent / "well_cell_types.csv")
rerun = wells[wells.setting == "baseline"].merge(supplied, on=KEYS)
rerun_check = pd.DataFrame({
    "quantity": ["n_cells", "Hypoblast fraction", "Hypoblast+Epi-Hypo fraction"],
    "max_abs_difference": [(rerun.n_cells_x - rerun.n_cells_y).abs().max(),
                           (rerun.hypoblast_fraction - rerun.Hypoblast).abs().max(),
                           (rerun.hypoblast_or_epihypo_fraction - rerun.Hypoblast - rerun["Epi-Hypo"]).abs().max()],
})

SETTINGS.to_csv(OUT / "settings.csv", index=False)
wells.to_csv(OUT / "well_hypoblast_by_setting.csv", index=False)
summary.round(4).to_csv(OUT / "summary.csv", index=False)
agreement.round(4).to_csv(OUT / "agreement.csv", index=False)
pd.concat(names, ignore_index=True).to_csv(OUT / "cluster_names.csv", index=False)
crosstab.to_csv(OUT / "baseline_vs_course_labels.csv")
rerun_check.to_csv(OUT / "rerun_check.csv", index=False)
print(summary[summary.readout == "hypoblast_fraction"].round(2).to_string(index=False))
print(agreement.round(3).to_string(index=False))
print(crosstab.to_string())
print(rerun_check.to_string(index=False))
