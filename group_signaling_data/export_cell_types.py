"""Label cells and export per-well cell-type and cell-size tables for all eleven conditions.

Run from the repository root:
    python group_signaling_data/export_cell_types.py
Reads the course data without changing it; writes well_cell_types.csv and well_cell_size.csv.

Labeling (notebook 08, adapted): Leiden clustering (resolution 0.3) of the DMSO and PBS control
cells on eight identity markers, cluster naming from cluster means, then a majority vote among
each cell's 15 nearest control cells. Cells labeled "artefact" are excluded from all summaries.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
from scipy.spatial import cKDTree
from sklearn.neighbors import NearestNeighbors

IDENTITY = ["Oct4", "Nanog", "Sox2", "GATA3", "GATA6", "PDGFRa", "GATA4", "SOX17"]
CONDITIONS = ["DMSO", "PBS", "IGF", "Wortmannin", "MK-2206", "INK128", "PF-4708671",
              "UCL-TRO-1938", "Glucose", "MEM AA", "Pd17"]
TYPES = ["Epiblast", "Epi-Hypo", "Hypoblast", "Epi-TE", "TE-like", "Other"]
KEYS = ["condition", "timepoint_h", "well"]
MIN_CELLS = 20          # size rows need at least this many cells of one type in a well


def name_cluster(row, share):
    """Name one control cluster from its mean identity markers; first match wins."""
    pluri = row[["Oct4", "Nanog", "Sox2"]].mean()
    if share < 0.005 or row[IDENTITY].min() < -3:
        return "artefact"
    if row.PDGFRa > 3 and row.GATA4 < 0.5 and row.GATA6 < 0.5:
        return "Other"
    if pluri > 0.3:
        if row.GATA4 > 1:
            return "Epi-Hypo"
        if row.GATA3 > 1:
            return "Epi-TE"
        return "Epiblast"
    if row.GATA4 > 1 and row.SOX17 > 1:
        return "Hypoblast"
    if row.GATA3 > 1:
        return "TE-like"
    return "Other"


def label_cells(data):
    """Return one row per cell in the eleven conditions, with its label, area, crowding and markers."""
    controls = sc.read_h5ad(data / "mcs2026_controls.h5ad")
    X = np.asarray(controls[:, IDENTITY].X)
    controls.obsm["X_identity"] = X
    sc.pp.neighbors(controls, n_neighbors=20, use_rep="X_identity", random_state=0)
    sc.tl.leiden(controls, resolution=0.3, key_added="cluster", flavor="igraph",
                 n_iterations=2, random_state=0)
    clusters = controls.obs.cluster.astype(str).values
    profile = pd.DataFrame(X, columns=IDENTITY).groupby(clusters).mean()
    share = pd.Series(clusters).value_counts(normalize=True)
    names = {k: name_cluster(profile.loc[k], share[k]) for k in profile.index}
    control_labels = pd.Series(clusters).map(names).astype(str).values

    cells = sc.read_h5ad(data / "mcs2026_intensity.h5ad")
    condition = cells.obs.condition.astype(str).str.strip().replace({"Sapanisertib/INK128": "INK128"})
    keep = condition.isin(CONDITIONS).values
    cells = cells[keep]
    nearest = NearestNeighbors(n_neighbors=15).fit(X).kneighbors(np.asarray(cells[:, IDENTITY].X))[1]
    classes = np.unique(control_labels)       # ties go to the alphabetically first label
    votes = np.searchsorted(classes, control_labels)[nearest]
    counts = np.stack([(votes == j).sum(1) for j in range(len(classes))], axis=1)

    table = pd.DataFrame({
        "condition": condition.values[keep],
        "timepoint_h": cells.obs.timepoint_h.astype(int).values,
        "well": cells.obs.well.astype(str).values,
        "cell_type": classes[counts.argmax(1)],
        "area": cells.obs.area.to_numpy(float),
        "x": cells.obs.x_in_well.to_numpy(float),
        "y": cells.obs.y_in_well.to_numpy(float),
        "p-S6": np.asarray(cells[:, "p-S6"].X).ravel(),
        "Foxo1": np.asarray(cells[:, "Foxo1"].X).ravel(),
    })
    # Crowding: mean distance to the five nearest cells in the same well (all segmented cells).
    table["crowding"] = np.nan
    for _, well in table.groupby(KEYS):
        xy = well[["x", "y"]].to_numpy()
        distance = cKDTree(xy).query(xy, k=6)[0][:, 1:]
        table.loc[well.index, "crowding"] = distance.mean(1)
    return table[table.cell_type != "artefact"]


def cell_type_table(cells):
    """One row per well: cell count, type proportions, mean p-S6 and Foxo1 within each type."""
    wells = cells.groupby(KEYS).size().rename("n_cells").to_frame()
    shares = cells.groupby(KEYS).cell_type.value_counts(normalize=True).unstack(fill_value=0)
    wells = wells.join(shares.reindex(columns=TYPES, fill_value=0).round(4))
    for marker in ["p-S6", "Foxo1"]:
        means = cells.groupby(KEYS + ["cell_type"])[marker].mean().unstack().reindex(columns=TYPES)
        wells = wells.join(means.round(3).add_prefix(f"{marker}_"))
    return wells.reset_index()


def cell_size_table(cells):
    """One row per well and type (>= MIN_CELLS cells): area, crowding and crowding-adjusted area.

    For each type and timepoint, a line fitted to DMSO cells predicts log area from log crowding;
    area_vs_expected is the well mean of observed minus predicted log area. It is left blank when
    fewer than two DMSO wells have enough cells of that type at that timepoint.
    """
    groups = cells.groupby(KEYS + ["cell_type"])
    size = groups.agg(n_cells=("area", "size"), median_area=("area", "median"),
                      crowding=("crowding", "median"))
    size = size[size.n_cells >= MIN_CELLS]
    cells = cells.join(size[[]].assign(kept=True), on=KEYS + ["cell_type"])
    cells = cells[cells.kept.notna()].assign(log_area=lambda d: np.log(d.area),
                                             log_crowding=lambda d: np.log(d.crowding))
    residuals = []
    for _, block in cells.groupby(["cell_type", "timepoint_h"]):
        reference = block[block.condition == "DMSO"]
        if reference.well.nunique() < 2:
            continue
        slope, intercept = np.polyfit(reference.log_crowding, reference.log_area, 1)
        residuals.append(block.log_area - (intercept + slope * block.log_crowding))
    cells["area_vs_expected"] = pd.concat(residuals)
    size = size.join(cells.groupby(KEYS + ["cell_type"]).area_vs_expected.mean())
    size["median_area"] = size.median_area.round(1)
    size["crowding"] = size.crowding.round(1)
    size["area_vs_expected"] = size.area_vs_expected.round(4)
    return size.reset_index()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    local = Path(__file__).resolve().parents[1] / "data"
    parser.add_argument("--data", type=Path, default=local if local.exists() else Path(
        "/cluster/project/mcsliberali/data_mcs_2026"))
    args = parser.parse_args()
    out = Path(__file__).resolve().parent

    cells = label_cells(args.data)
    order = {c: i for i, c in enumerate(CONDITIONS)}
    for name, table in [("well_cell_types.csv", cell_type_table(cells)),
                        ("well_cell_size.csv", cell_size_table(cells))]:
        table = table.sort_values(KEYS, key=lambda s: s.map(order) if s.name == "condition" else s)
        table.to_csv(out / name, index=False)
        print(f"Saved {len(table)} rows to {out / name}")
