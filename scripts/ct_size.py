"""Do the inhibitors make cells smaller? Within cell type, per well, with and without a crowding correction."""
import os
import numpy as np, pandas as pd, scanpy as sc
from scipy.spatial import cKDTree
from scipy.stats import mannwhitneyu
from sklearn.neighbors import KNeighborsClassifier

pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 200)
DATA = "/cluster/project/mcsliberali/data_mcs_2026/"
OUT = os.path.expanduser("~/mcs_celltypes/")   # your own output folder on Euler

# --- cell types (same rules as the notebook) ---
c = sc.read_h5ad(OUT + "controls_clustered.h5ad")
ident = list(c.uns["panels"]["identity"])
X = np.asarray(c.obsm["X_identity"], dtype=float)
def name(row, share):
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
vote = KNeighborsClassifier(n_neighbors=15).fit(X, labels)

full = sc.read_h5ad(DATA + "mcs2026_intensity.h5ad")
G1 = ["DMSO", "PBS", "MK-2206", "Sapanisertib/INK128", "IGF"]
sub = full[full.obs["condition"].astype(str).isin(G1)]
df = sub.obs[["condition", "timepoint_h", "well", "area", "x_in_well", "y_in_well"]].copy()
for col in ["condition", "well"]: df[col] = df[col].astype(str)
df["timepoint_h"] = df["timepoint_h"].astype(int)
df["condition"] = df["condition"].replace({"Sapanisertib/INK128": "INK128"})
df["cell_type"] = vote.predict(np.asarray(sub[:, ident].X, dtype=float))

# --- crowding: mean distance to the 5 nearest cells in the same well ---
df["nn5"] = np.nan
for w, idx in df.groupby("well").indices.items():
    xy = df.iloc[idx][["x_in_well", "y_in_well"]].to_numpy()
    d, _ = cKDTree(xy).query(xy, k=min(6, len(xy)))
    df.iloc[idx, df.columns.get_loc("nn5")] = d[:, 1:].mean(axis=1)
df = df[(df.cell_type != "artefact") & (df.area > 0) & (df.nn5 > 0)].copy()
df["log_area"], df["log_nn5"] = np.log(df.area), np.log(df.nn5)
print("cells:", len(df))
print("\nunits check: area and nn5 medians", df.area.median(), df.nn5.median())

# --- crowding model fitted on DMSO cells, per cell type x time ---
df["resid"] = np.nan
print("\n### DMSO: slope of log(area) on log(neighbour distance), per type x time (1 = area grows with space)")
slopes = {}
for (ct, t), g in df[df.condition == "DMSO"].groupby(["cell_type", "timepoint_h"]):
    if len(g) < 200: continue
    b, a = np.polyfit(g.log_nn5, g.log_area, 1); slopes[(ct, t)] = round(b, 2)
    m = (df.cell_type == ct) & (df.timepoint_h == t)
    df.loc[m, "resid"] = df.loc[m, "log_area"] - (a + b * df.loc[m, "log_nn5"])
print(pd.Series(slopes).unstack().to_string())

# --- per well x type ---
keys = ["condition", "timepoint_h", "well", "cell_type"]
w = df.groupby(keys).agg(n=("area", "size"), area=("area", "median"), log_area=("log_area", "mean"),
                         resid=("resid", "mean"), nn5=("nn5", "median")).reset_index()
w = w[w.n >= 20]
w.to_csv(OUT + "group1_size_wells.csv", index=False)

print("\n### Median cell area per well (pixels), mean of wells")
print(w.pivot_table(index=["cell_type", "timepoint_h"], columns="condition", values="area").round(0).to_string())
print("\n### Median distance to 5 nearest cells per well (pixels; bigger = less crowded)")
print(w[w.cell_type == "Epiblast"].pivot_table(index="timepoint_h", columns="condition", values="nn5").round(1).to_string())

def pct_vs_dmso(col):
    m = w.groupby(["cell_type", "condition", "timepoint_h"])[col].mean()
    out = {}
    for ct in w.cell_type.unique():
        for cond in ["MK-2206", "INK128", "IGF", "PBS"]:
            try: out[(ct, cond)] = (100 * (np.exp(m.loc[(ct, cond)] - m.loc[(ct, "DMSO")]) - 1)).round(0)
            except KeyError: pass
    return pd.DataFrame(out).T
print("\n### Area vs DMSO (%), raw");                    print(pct_vs_dmso("log_area").to_string())
print("\n### Area vs DMSO (%), corrected for crowding");  print(pct_vs_dmso("resid").to_string())

print("\n### Well-level tests, pooled over times (each well minus DMSO mean at its time)")
def test(ct, col, trt, times=(36, 48, 60, 84)):
    r = w[(w.cell_type == ct) & w.timepoint_h.isin(times)]
    dm = r[r.condition == "DMSO"].groupby("timepoint_h")[col].mean()
    x = r[col] - r.timepoint_h.map(dm)
    a, b = x[r.condition == trt], x[r.condition == "DMSO"]
    if len(a) < 3: return None
    return f"{100*(np.exp(a.mean())-1):+.0f}% (n={len(a)}v{len(b)}, p={mannwhitneyu(a, b, method='exact' if len(a)+len(b)<30 else 'auto').pvalue:.1g})"
for ct in ["Epiblast", "TE-like", "Other", "Hypoblast"]:
    times = (60, 84) if ct == "Hypoblast" else (36, 48, 60, 84)
    for col in ["log_area", "resid"]:
        print(f"{ct:10s} {('raw' if col=='log_area' else 'crowding-corrected'):19s}",
              {t: test(ct, col, t, times) for t in ["MK-2206", "INK128", "IGF"]})
