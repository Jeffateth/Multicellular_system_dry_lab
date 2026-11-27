"""Stage 1: are three cell types enough? Explore the control cells only."""
import os
import numpy as np, pandas as pd, scanpy as sc
from sklearn.metrics import adjusted_rand_score

pd.set_option("display.width", 200); pd.set_option("display.max_columns", 50); pd.set_option("display.max_rows", 200)
DATA = "/cluster/project/mcsliberali/data_mcs_2026/"
OUT = os.path.expanduser("~/mcs_celltypes/")   # your own output folder on Euler

c = sc.read_h5ad(DATA + "mcs2026_controls.h5ad")
ident = list(c.uns["panels"]["identity"])
X = np.asarray(c[:, ident].X, dtype=float)
c.obsm["X_identity"] = X
# Same graph as the notebook appendix (chapter 08 settings).
sc.pp.neighbors(c, n_neighbors=20, use_rep="X_identity", random_state=0, key_added="identity")

def leiden(res, seed=0):
    key = f"l{res}_s{seed}"
    sc.tl.leiden(c, resolution=res, key_added=key, flavor="igraph", n_iterations=2,
                 random_state=seed, neighbors_key="identity")
    return key

def profile(key):
    p = pd.DataFrame(X, columns=ident).groupby(c.obs[key].values, observed=True).mean()
    n = c.obs[key].value_counts()
    p["n"] = n.reindex(p.index).values
    p["pct"] = 100 * p["n"] / c.n_obs
    return p.round(2)

print("\n### Resolution sweep (seed 0)")
for res in [0.1, 0.2, 0.3, 0.4, 0.6]:
    key = leiden(res)
    print(f"\n-- resolution {res}: {c.obs[key].nunique()} clusters")
    print(profile(key).to_string())

print("\n### Seed stability at resolution 0.3")
for s in [1, 2, 3, 4]:
    leiden(0.3, s)
base = c.obs["l0.3_s0"]
for s in [1, 2, 3, 4]:
    other = c.obs[f"l0.3_s{s}"]
    ari = adjusted_rand_score(base, other)
    # best Jaccard match of every seed-0 cluster in this seed
    jac = {}
    for k in base.cat.categories:
        a = base == k
        jac[k] = max(((a & (other == j)).sum() / (a | (other == j)).sum()) for j in other.cat.categories)
    print(f"seed {s}: {other.nunique()} clusters, ARI vs seed 0 = {ari:.3f}; best Jaccard per seed-0 cluster:",
          {k: round(v, 2) for k, v in jac.items()})

print("\n### Where do the resolution-0.3 clusters sit inside the resolution-0.1 clusters? (cells)")
print(pd.crosstab(c.obs["l0.3_s0"], c.obs["l0.1_s0"], margins=True).to_string())

print("\n### PAGA connectivity between resolution-0.3 clusters")
sc.tl.paga(c, groups="l0.3_s0", neighbors_key="identity")
con = pd.DataFrame(c.uns["paga"]["connectivities"].toarray(),
                   index=c.obs["l0.3_s0"].cat.categories, columns=c.obs["l0.3_s0"].cat.categories)
print(con.round(3).to_string())

print("\n### Share of control cells in each resolution-0.3 cluster, by time (%)")
print((100 * pd.crosstab(c.obs["l0.3_s0"], c.obs["timepoint_h"], normalize="columns")).round(1).to_string())
print("\n### ... by control (DMSO vs PBS) (%)")
print((100 * pd.crosstab(c.obs["l0.3_s0"], c.obs["condition"], normalize="columns")).round(1).to_string())

print("\n### Technical checks per resolution-0.3 cluster")
obs = c.obs.assign(cl=c.obs["l0.3_s0"].values)
per_well = pd.crosstab(obs["cl"], obs["well"])
tech = pd.DataFrame({
    "wells_with_>=1%": (per_well.div(per_well.sum(0), axis=1) >= 0.01).sum(1),
    "top_well_share_of_cluster": (per_well.max(1) / per_well.sum(1)).round(3),
    "area": obs.groupby("cl", observed=True)["area"].median().round(0),
    "dapi": obs.groupby("cl", observed=True)["dapi"].median().round(1),
    "border_ext": obs.groupby("cl", observed=True)["is_border_external"].mean().round(3),
    "n_wells_total": per_well.shape[1],
})
print(tech.to_string())

print("\n### All 38 markers, cluster means (control-cell scale)")
allm = c.to_df().groupby(obs["cl"].values, observed=True).mean().round(2)
print(allm.T.to_string())

c.write_h5ad(OUT + "controls_clustered.h5ad", compression="gzip")
print("\nsaved", OUT + "controls_clustered.h5ad")
