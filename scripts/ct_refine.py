"""Stage 2: name refined cell types with written rules, test their stability, project to the plate."""
import os
import numpy as np, pandas as pd, scanpy as sc
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors

pd.set_option("display.width", 200); pd.set_option("display.max_columns", 50); pd.set_option("display.max_rows", 300)
DATA = "/cluster/project/mcsliberali/data_mcs_2026/"
OUT = os.path.expanduser("~/mcs_celltypes/")   # your own output folder on Euler

c = sc.read_h5ad(OUT + "controls_clustered.h5ad")
ident = list(c.uns["panels"]["identity"])
X = np.asarray(c.obsm["X_identity"], dtype=float)
TYPES = ["Epiblast", "Epi-Hypo transition", "Hypoblast", "Epi-TE transition", "TE-like",
         "SOX17-only", "Unassigned", "artefact"]

def name(row, share):
    """First matching rule wins. Values are cluster means in control-cell SDs."""
    pluri = row[["Oct4", "Nanog", "Sox2"]].mean()
    if share < 0.005 or row[ident].min() < -3:
        return "artefact"                                   # tiny, or a failed stain
    if row["PDGFRa"] > 3 and row["GATA4"] < 0.5 and row["GATA6"] < 0.5:
        return "Unassigned"                                 # one stain bright, no lineage support
    if pluri > 0.3:
        if row["GATA4"] > 1:  return "Epi-Hypo transition"  # pluripotent + hypoblast at once
        if row["GATA3"] > 1:  return "Epi-TE transition"    # pluripotent + TE at once
        return "Epiblast"
    if row["GATA4"] > 1 and row["SOX17"] > 1: return "Hypoblast"
    if row["GATA3"] > 1:  return "TE-like"
    if row["SOX17"] > 1:  return "SOX17-only"
    return "Unassigned"

def label(key):
    prof = pd.DataFrame(X, columns=ident).groupby(c.obs[key].values, observed=True).mean()
    share = c.obs[key].value_counts(normalize=True)
    names = {k: name(prof.loc[k], share[k]) for k in prof.index}
    return c.obs[key].map(names).astype(str).values, names

c.obs["cell_type"], names = label("l0.3_s0")
print("### Names given to the resolution-0.3 (seed 0) clusters:", names)
print((100 * c.obs["cell_type"].value_counts(normalize=True)).round(2).to_string())

print("\n### Old 3-type label (res 0.1) vs new label, control cells")
old, oldnames = label("l0.1_s0")
oldmap = {"Epi-Hypo transition": "Epiblast"}  # the old rule filed these as Epiblast; show raw
print("old names:", oldnames)
print(pd.crosstab(pd.Series(c.obs["cell_type"].values, name="new"), pd.Series(old, name="old (res 0.1, same rules)")).to_string())

print("\n### Stability: share of cells keeping the same new label under other clusterings")
for key in ["l0.3_s1", "l0.3_s2", "l0.3_s3", "l0.3_s4", "l0.2_s0", "l0.4_s0", "l0.6_s0"]:
    other, _ = label(key)
    agree = pd.Series(other == c.obs["cell_type"].values).groupby(c.obs["cell_type"].values).mean()
    print(f"{key}: overall {np.mean(other == c.obs['cell_type'].values):.1%} | " +
          ", ".join(f"{t} {agree.get(t, np.nan):.0%}" for t in TYPES))

print("\n### Control-cell shares of each new type by time (%)")
print((100 * pd.crosstab(c.obs["cell_type"], c.obs["timepoint_h"], normalize="columns")).round(1).to_string())

# ---- project onto the whole plate (same vote as the notebook appendix) ----
full = sc.read_h5ad(DATA + "mcs2026_intensity.h5ad")
Xf = np.asarray(full[:, ident].X, dtype=float)
vote = KNeighborsClassifier(n_neighbors=15).fit(X, c.obs["cell_type"].values)
full.obs["cell_type"] = vote.predict(Xf)

# how far are cells from the control reference?
nn = NearestNeighbors(n_neighbors=2).fit(X)
d_ctrl = nn.kneighbors(X)[0][:, 1]                 # leave-one-out distance for controls
cut = np.quantile(d_ctrl, 0.99)
d_all = nn.kneighbors(Xf, n_neighbors=1)[0][:, 0]
full.obs["far"] = d_all > cut

G1 = ["DMSO", "PBS", "MK-2206", "Sapanisertib/INK128", "IGF"]
print("\n### Share of cells further from every control cell than 99% of controls are (%)")
print((100 * full.obs.groupby("condition", observed=True)["far"].mean()).round(2).loc[G1].to_string())

print("\n### Whole-plate shares (%), new types")
print((100 * full.obs["cell_type"].value_counts(normalize=True)).round(2).to_string())

# ---- per-well table for the group-1 conditions ----
sub = full[full.obs["condition"].isin(G1)]
t = sub.to_df()[["p-S6", "Foxo1"]].join(sub.obs[["condition", "timepoint_h", "well", "cell_type", "far"]])
t["condition"] = t["condition"].astype(str).replace({"Sapanisertib/INK128": "INK128"})
t = t[t["cell_type"] != "artefact"]
keys = ["condition", "timepoint_h", "well"]
wells = (t.groupby(keys).size().rename("n_cells").to_frame()
         .join(t.groupby(keys)["cell_type"].value_counts(normalize=True).unstack(fill_value=0)))
for m in ["p-S6", "Foxo1"]:
    wells = wells.join(t.groupby(keys + ["cell_type"])[m].mean().unstack().add_prefix(m + "_"))
wells = wells.reset_index()
wells.to_csv(OUT + "group1_wells_refined.csv", index=False)
print("\nsaved", OUT + "group1_wells_refined.csv", wells.shape)

order = [x for x in TYPES if x in wells.columns]
print("\n### Mean share per condition and time (%), average of wells")
print((100 * wells.groupby(["condition", "timepoint_h"])[order].mean()).round(1).to_string())

print("\n### p-S6 and Foxo1 inside each type: treatment minus DMSO, averaged over the four times")
for m in ["p-S6", "Foxo1"]:
    cols = [f"{m}_{x}" for x in order if f"{m}_{x}" in wells]
    s = wells.groupby(["condition", "timepoint_h"])[cols].mean()
    diff = s.drop("DMSO", level="condition").sub(s.loc["DMSO"], level="timepoint_h")
    print(f"-- {m}"); print(diff.groupby("condition").mean().round(2).to_string())
