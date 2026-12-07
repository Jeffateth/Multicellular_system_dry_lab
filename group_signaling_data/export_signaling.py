"""Export normalized well means for the expanded signaling comparison.

Run from the repository root:
    python group_signaling_data/export_signaling.py
Reads downloaded or shared data without changing it. No additional normalization or cell labeling.
"""
import argparse
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

TREATMENTS = ["IGF", "Wortmannin", "MK-2206", "INK128", "PF-4708671",
              "UCL-TRO-1938", "Glucose", "MEM AA", "Pd17"]
MARKERS = ["Foxo3a", "Foxo1", "FGFR1", "PDGFRa", "beta-Catenin",
           "YAP1", "p-S6", "p-AKT", "c-Myc", "RNAPII-pS5"]
KEYS = ["condition", "timepoint_h", "well"]


def export(source, output):
    cells = ad.read_h5ad(source, backed="r")
    try:
        missing = set(MARKERS) - set(cells.var_names)
        if missing:
            raise ValueError(f"Missing signaling markers: {sorted(missing)}")
        meta = cells.obs[KEYS].copy()
        meta["condition"] = meta.condition.astype(str).str.strip().replace(
            {"Sapanisertib/INK128": "INK128"})
        meta["well"] = meta.well.astype(str)
        meta["timepoint_h"] = pd.to_numeric(meta.timepoint_h.astype(str))
        wanted = TREATMENTS + ["DMSO", "PBS"]
        missing = set(wanted) - set(meta.condition)
        if missing:
            raise ValueError(f"Missing conditions: {sorted(missing)}")
        indices = cells.var_names.get_indexer(MARKERS)
        parts = []
        for start in range(0, cells.n_obs, 50000):
            stop = min(start + 50000, cells.n_obs)
            block = meta.iloc[start:stop].reset_index(drop=True)
            keep = block.condition.isin(wanted).to_numpy()
            if not keep.any():
                continue
            values = cells.X[start:stop, :]
            if hasattr(values, "toarray"):
                values = values.toarray()
            values = np.asarray(values, dtype=float)[keep][:, indices]
            if not np.isfinite(values).all():
                raise ValueError("Non-finite marker values; check the prepared input.")
            frame = block.loc[keep].reset_index(drop=True).join(
                pd.DataFrame(values, columns=MARKERS))
            frame["n_cells"] = 1
            parts.append(frame.groupby(KEYS, observed=True)[MARKERS + ["n_cells"]].sum())
        sums = pd.concat(parts).groupby(level=KEYS).sum()
        means = sums[MARKERS].div(sums.n_cells, axis=0)
        means["n_cells"] = sums.n_cells.astype(int)
        output.parent.mkdir(parents=True, exist_ok=True)
        means.reset_index().to_csv(output, index=False)
        print(f"Saved {len(means)} wells and {len(MARKERS)} markers to {output}")
    finally:
        cells.file.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    local_input = Path(__file__).resolve().parents[1] / "data/mcs2026_intensity.h5ad"
    parser.add_argument("--input", type=Path, default=local_input if local_input.exists() else Path(
        "/cluster/project/mcsliberali/data_mcs_2026/mcs2026_intensity.h5ad"))
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name(
        "well_signaling_expanded.csv"))
    args = parser.parse_args()
    export(args.input, args.output)
