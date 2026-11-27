"""UMAP for the presentation: map built on control cells, treated cells (84 h) placed onto it."""
import os
import numpy as np, pandas as pd, scanpy as sc, umap
from sklearn.neighbors import KNeighborsClassifier

DATA = "/cluster/project/mcsliberali/data_mcs_2026/"
OUT = os.path.expanduser("~/mcs_celltypes/")   # your own output folder on Euler
rng = np.random.default_rng(0)

c = sc.read_h5ad(OUT + "controls_clustered.h5ad")
ident = list(c.uns["panels"]["identity"])
X = np.asarray(c.obsm["X_identity"], dtype=float)

def name(row, share):                      # same rules as the notebook
    pluri = row[["Oct4", "Nanog", "Sox2"]].mean()
    if share < 0.005 or row[ident].min() < -3: return "artefact"
    if row["PDGFRa"] > 3 and row["GATA4"] < 0.5 and row["GATA6"] < 0.5: return "Other"
    if pluri > 0.3:
        if row["GATA4"] > 1: return "Epi-Hypo"
        if row["GATA3"] > 1: return "Epi-TE"
        return "Epiblast"
    if row["GATA4"] > 1 and row["SOX17"] > 1: return "Hypoblast"
    if row["GATA3"] > 1: return "TE-like"
    return "Other"

prof = pd.DataFrame(X, columns=ident).groupby(c.obs["l0.3_s0"].values, observed=True).mean()
share = c.obs["l0.3_s0"].value_counts(normalize=True)
labels = c.obs["l0.3_s0"].map({k: name(prof.loc[k], share[k]) for k in prof.index}).astype(str).values

# Map: 20,000 random control cells (all times), artefact left out.
keep = np.flatnonzero(labels != "artefact")
ref = rng.choice(keep, 20000, replace=False)
reducer = umap.UMAP(n_neighbors=20, min_dist=0.3, random_state=0).fit(X[ref])
ctrl = pd.DataFrame(reducer.embedding_, columns=["x", "y"])
ctrl["cell_type"] = labels[ref]
ctrl["condition"] = c.obs["condition"].astype(str).values[ref]
ctrl["timepoint_h"] = c.obs["timepoint_h"].astype(int).values[ref]
ctrl["set"] = "controls"

# 84 h: 6,000 random cells each from DMSO, MK-2206, INK128, placed on the same map.
full = sc.read_h5ad(DATA + "mcs2026_intensity.h5ad")
obs = full.obs
vote = KNeighborsClassifier(n_neighbors=15).fit(X, labels)
parts = []
for cond in ["DMSO", "MK-2206", "Sapanisertib/INK128"]:
    idx = np.flatnonzero((obs["condition"].astype(str) == cond).values & (obs["timepoint_h"].astype(int) == 84).values)
    idx = rng.choice(idx, min(6000, len(idx)), replace=False)
    Xi = np.asarray(full[idx, ident].X, dtype=float)
    lab = vote.predict(Xi)
    ok = lab != "artefact"
    e = reducer.transform(Xi[ok])
    parts.append(pd.DataFrame({"x": e[:, 0], "y": e[:, 1], "cell_type": lab[ok],
                               "condition": cond.replace("Sapanisertib/INK128", "INK128"),
                               "timepoint_h": 84, "set": "84h"}))
out = pd.concat([ctrl] + parts, ignore_index=True)
out["x"] = out["x"].round(3); out["y"] = out["y"].round(3)
out.to_csv(OUT + "umap_coords.csv", index=False)
print(out.groupby(["set", "condition"]).size())
print((100 * out[out.set == "84h"].groupby("condition")["cell_type"].value_counts(normalize=True)).round(1).unstack())
