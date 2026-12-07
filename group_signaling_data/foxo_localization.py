"""Exploratory test for FOXO nuclear accumulation using whole-cell image features.

Run from the repository root:
    python group_signaling_data/foxo_localization.py
Writes foxo_wells.csv, foxo_validation.csv and figures/foxo/*.png.

Readouts per cell and stain:
  SD/mean, max/mean      fluorescence concentration
  distance to DAPI       Euclidean distance over 17 standardized texture features
  distance to cytoplasm  median of the same distance to each cytoplasmic reference stain
Texture distance is not colocalization. Cells labeled "artefact" are excluded (export_cell_types.py).
"""
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from export_cell_types import CONDITIONS, KEYS, MIN_CELLS, label_cells

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent
FIGURES = ROOT / "figures" / "foxo"
FOXO = ["Foxo1", "Foxo3a"]
NUCLEAR = ["Oct4", "Nanog", "Sox2", "GATA6", "GATA3", "RNAPII-pS5", "Ki67"]
CYTOPLASMIC = ["a-Tubulin", "Mitochondria", "Calreticulin", "HSP90", "GRP78", "LAMP1"]
STAINS = FOXO + ["DAPI"] + NUCLEAR + CYTOPLASMIC
HARALICK = [f"Haralick-{a}-{m}-{s}" for a in ["Mean", "Range"]
            for m in ["correlation", "info-measure-corr-1", "info-measure-corr-2"] for s in [2, 5]]
LAWS = ["EE", "ES", "LE", "LS", "SS"]          # each as a log ratio to LL
READOUTS = ["SD/mean", "max/mean", "distance to DAPI", "distance to cytoplasm"]
TREATMENTS = [c for c in CONDITIONS if c not in ("DMSO", "PBS")]
MAIN = {"Wortmannin": "#f2a600", "MK-2206": "#257de0", "INK128": "#f47230"}
TIMES = [36, 48, 60, 84]
CHUNK = 20000


def feature_names(channel):
    return ([f"cells_Intensity_{s}_intensity_{channel}" for s in ["mean", "max", "std"]]
            + [f"cells_Texture_{x}_{channel}" for x in HARALICK]
            + [f"cells_Texture_LTE_{x}_{channel}" for x in LAWS + ["LL"]])


class FeatureTable:
    def __init__(self, path):
        self.file = h5py.File(path, "r")
        text = lambda d: d.asstr()[:]
        self.ids = pd.Index(text(self.file["obs"][self.file["obs"].attrs["_index"]]))
        var = text(self.file["var"][self.file["var"].attrs["_index"]])
        column = {v: i for i, v in enumerate(var)}
        stainings = pd.read_csv(ROOT / "metadata" / "stainings.csv")
        stainings = stainings[stainings.failed.astype(str) != "True"]
        channel = {r.marker: f"{r.channel}_{r['round']}" for _, r in stainings.iterrows()}
        channel["DAPI"] = "DAPI_0"
        self.columns = {m: [column[n] for n in feature_names(channel[m])] for m in STAINS}
        self.need = sorted({c for cols in self.columns.values() for c in cols})

    def read(self, rows):
        """rows: sorted positions. Returns per stain (SD/mean, max/mean, 17 texture features)."""
        block = self.file["X"][rows[0]:rows[-1] + 1][:, self.need][rows - rows[0]].astype(float)
        position = {c: k for k, c in enumerate(self.need)}
        out = {}
        for marker, cols in self.columns.items():
            v = block[:, [position[c] for c in cols]]
            mean, maximum, sd = v[:, 0], v[:, 1], v[:, 2]
            haralick = v[:, 3:3 + len(HARALICK)]
            laws = v[:, 3 + len(HARALICK):]
            texture = np.column_stack([haralick, np.log(laws[:, :-1] / laws[:, -1:])])
            texture[~np.isfinite(texture)] = np.nan
            out[marker] = (sd / mean, maximum / mean, texture)
        return out


def main():
    cells = label_cells(ROOT / "data")
    # label_cells indexes rows by position among the kept cells of the intensity table.
    with h5py.File(ROOT / "data" / "mcs2026_intensity.h5ad", "r") as f:
        obs = f["obs"]
        ids = obs[obs.attrs["_index"]].asstr()[:]
        cond = obs["condition"]
        names = pd.Series(cond["categories"].asstr()[:][cond["codes"][:]]).str.strip()
    names = names.replace({"Sapanisertib/INK128": "INK128"})
    ids = ids[names.isin(CONDITIONS).to_numpy()]

    table = FeatureTable(ROOT / "data" / "mcs2026_full.h5ad")
    cells["row"] = table.ids.get_indexer(ids[cells.index])
    assert (cells.row >= 0).all()
    cells = cells.sort_values("row").reset_index(drop=True)
    print(f"{len(cells)} cells after artefact exclusion")

    # Standardize texture features on reference stains in DMSO cells at 60 h.
    reference = cells.row[(cells.condition == "DMSO") & (cells.timepoint_h == 60)].to_numpy()
    data = table.read(reference)
    pool = np.concatenate([data[m][2] for m in ["DAPI"] + NUCLEAR + CYTOPLASMIC])
    centre, scale = np.nanmean(pool, 0), np.nanstd(pool, 0)

    parts = []
    for start in range(0, len(cells), CHUNK):
        chunk = cells.iloc[start:start + CHUNK]
        data = table.read(chunk.row.to_numpy())
        z = {m: (data[m][2] - centre) / scale for m in STAINS}
        for marker in STAINS:
            to_dapi = np.linalg.norm(z[marker] - z["DAPI"], axis=1)
            to_cyto = np.median([np.linalg.norm(z[marker] - z[c], axis=1)
                                 for c in CYTOPLASMIC if c != marker], axis=0)
            values = [data[marker][0], data[marker][1],
                      to_dapi if marker != "DAPI" else np.full(len(chunk), np.nan), to_cyto]
            part = chunk[KEYS + ["cell_type"]].copy()
            part["marker"] = marker
            for name, v in zip(READOUTS, values):
                part[name] = np.where(np.isfinite(v), v, np.nan).astype("float32")
            parts.append(part)
    long = pd.concat(parts, ignore_index=True)

    # One value per well (median over cells): all cells, then within each cell type.
    group = ["marker", "cell_type"] + KEYS
    everyone = long.assign(cell_type="All")
    wells = []
    for frame in [everyone, long]:
        grouped = frame.groupby(group)
        summary = grouped[READOUTS].median()
        summary["n_cells"] = grouped.size()
        wells.append(summary[summary.n_cells >= MIN_CELLS])
    wells = pd.concat(wells).reset_index()

    # Change from the mean of DMSO wells of the same stain, cell type and time.
    block = ["marker", "cell_type", "timepoint_h"]
    dmso = wells[wells.condition == "DMSO"].groupby(block)[READOUTS].mean()
    base = wells[block].join(dmso, on=block)
    for name in READOUTS:
        wells[f"change in {name}"] = wells[name] - base[name]
    wells.round(4).to_csv(OUT / "foxo_wells.csv", index=False)

    # Validation: DMSO wells, is each reference stain closer to its own class?
    check = wells[(wells.condition == "DMSO") & (wells.cell_type == "All")
                  & wells.marker.isin(NUCLEAR + CYTOPLASMIC)]
    check = check.groupby("marker")[["distance to DAPI", "distance to cytoplasm"]].mean()
    check["expected"] = ["nuclear" if m in NUCLEAR else "cytoplasmic" for m in check.index]
    closer = np.where(check["distance to DAPI"] < check["distance to cytoplasm"],
                      "nuclear", "cytoplasmic")
    check["correct"] = closer == check.expected
    check = check.sort_values(["expected", "marker"])
    check.round(2).to_csv(OUT / "foxo_validation.csv")
    print(check.round(2).to_string())
    print(f"Correct: {check.correct.sum()} of {len(check)}")

    plot(wells)


def points(ax, wells, condition, colour, column, offset=0.0):
    own = wells[wells.condition == condition]
    x = own.timepoint_h.map({t: i for i, t in enumerate(TIMES)}) + offset
    ax.scatter(x, own[column], s=22, color=colour, zorder=3)
    mean = own.groupby("timepoint_h")[column].mean().reindex(TIMES)
    ax.plot(np.arange(len(TIMES)) + offset, mean, color=colour, lw=1.5)


def style(ax):
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(range(len(TIMES)), TIMES)
    ax.spines[["top", "right"]].set_visible(False)


def save(fig, name):
    fig.savefig(FIGURES / name, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot(wells):
    FIGURES.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 12})

    # 1. The three inhibitors, all cells and within each major cell type; dots are wells.
    for cell_type in ["All", "Epiblast", "Hypoblast", "TE-like"]:
        fig, axes = plt.subplots(4, 2, figsize=(10, 12), sharex=True, sharey="row")
        for j, marker in enumerate(FOXO):
            subset = wells[(wells.marker == marker) & (wells.cell_type == cell_type)]
            for i, readout in enumerate(READOUTS):
                ax = axes[i, j]
                column = f"change in {readout}"
                points(ax, subset, "DMSO", "#999999", column, -0.24)
                for k, (condition, colour) in enumerate(MAIN.items()):
                    points(ax, subset, condition, colour, column, -0.08 + 0.16 * k)
                style(ax)
                if j == 0:
                    ax.set_ylabel(f"change in\n{readout}")
                if i == 0:
                    ax.set_title(marker)
        for ax in axes[-1]:
            ax.set_xlabel("time (h)")
        handles = [plt.Line2D([], [], marker="o", ls="", color=c, label=n)
                   for n, c in {"DMSO": "#999999", **MAIN}.items()]
        fig.legend(handles=handles, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 0.99))
        fig.tight_layout()
        save(fig, f"foxo_inhibitors_{cell_type}.png")

    # 2. All nine treatments, all cells.
    for marker in FOXO:
        subset = wells[(wells.marker == marker) & (wells.cell_type == "All")]
        fig, axes = plt.subplots(4, len(TREATMENTS), figsize=(24, 11), sharex=True, sharey="row")
        for j, condition in enumerate(TREATMENTS):
            for i, readout in enumerate(READOUTS):
                ax = axes[i, j]
                points(ax, subset, "DMSO", "#999999", f"change in {readout}", -0.12)
                points(ax, subset, condition, "#257de0", f"change in {readout}", 0.12)
                style(ax)
                if j == 0:
                    ax.set_ylabel(f"change in\n{readout}")
                if i == 0:
                    ax.set_title(condition)
        fig.suptitle(f"{marker}: blue = treatment, gray = DMSO; dots = wells")
        fig.tight_layout()
        save(fig, f"{marker}_all_treatments.png")

    # 3. Do the reference stains shift too? Mean change per stain, with every well as a dot.
    stains = FOXO + NUCLEAR + CYTOPLASMIC + ["DAPI"]
    fig, axes = plt.subplots(2, 3, figsize=(15, 11), sharey=True, sharex="row")
    for i, readout in enumerate(["distance to DAPI", "distance to cytoplasm"]):
        for j, (condition, colour) in enumerate(MAIN.items()):
            ax = axes[i, j]
            own = wells[(wells.condition == condition) & (wells.cell_type == "All")]
            for y, marker in enumerate(stains):
                v = own.loc[own.marker == marker, f"change in {readout}"]
                ax.scatter(v, np.full(len(v), y), s=14, color=colour, alpha=0.5)
                if v.notna().any():
                    ax.plot([v.mean()] * 2, [y - 0.35, y + 0.35], color="black", lw=2)
            ax.axvline(0, color="black", lw=0.8)
            ax.axhspan(-0.5, 1.5, color="#eeeeee", zorder=0)
            ax.set_yticks(range(len(stains)), stains)
            ax.set_title(condition)
            ax.set_xlabel(f"change in {readout}")
    axes[0, 0].invert_yaxis()
    fig.tight_layout()
    save(fig, "reference_stain_shifts.png")


if __name__ == "__main__":
    main()
