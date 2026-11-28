# Group 5 · Growth signals in differentiating stem cells

MCS 2026 group project. We blocked the PI3K → AKT → mTOR pathway in differentiating human naive stem cells (HNES1) with **MK-2206** (blocks AKT) or **INK128** (blocks mTOR), or boosted it with **IGF**, and asked what happens to the pathway signal and to the cell types over 84 hours.

**Findings**

1. Both inhibitors are associated with lower p-S6, the pathway's output readout. By 84 h the controls fall to a similar level. IGF stays close to DMSO.
2. Inhibitor-treated cultures contain a smaller fraction, and far fewer, hypoblast-labelled cells (the cells that would form the yolk sac). This holds across nine different labelling settings.
3. p-S6 is lower even within each cell type, so a change in the cell-type mix alone cannot explain it.

The notebook reads as three questions (signal, cell-type mix, signal within each type), followed by optional sections: other pathway readouts, statistics, a labelling sensitivity check, and methods.

## Run it

```bash
pip install -r requirements.txt
jupyter lab group_signaling.ipynb
```

The notebook runs on a laptop in seconds. It only needs the small well-level tables in `group_signaling_data/`.

## What's here

| Path | Content |
| --- | --- |
| `group_signaling.ipynb` | The analysis: three findings, one figure each, and the tests |
| `group_signaling_data/well_markers.csv` | Average p-S6, p-AKT, Foxo1, Foxo3a per well |
| `group_signaling_data/well_cell_types.csv` | Share of each cell type per well, and p-S6 / Foxo1 inside each type |
| `group_signaling_data/well_cell_size.csv` | Cell area and crowding per well and cell type |
| `group_signaling_data/sensitivity/` | Hypoblast result under nine labelling settings, and `run_sensitivity.py`, which produces it on Euler |
| `scripts/` | The Euler scripts that made these tables from the course's cell-level data |

## Rebuilding the tables (optional, on Euler)

The scripts read the course data in `/cluster/project/mcsliberali/data_mcs_2026/` and write to `~/mcs_celltypes/`. Run them in this order with the course environment, e.g. as a Slurm job:

1. `ct_explore.py` clusters the control cells
2. `ct_refine.py` names the cell types and builds the per-well cell-type table
3. `ct_size.py` builds the cell-size table
4. `ct_umap.py` (optional) computes UMAP coordinates
5. `group_signaling_data/sensitivity/run_sensitivity.py` reruns the labelling under each setting (run from the repository root; it writes into that folder)

The tables in `group_signaling_data/` were then tidied from these outputs (the "SOX17-only" and "Unassigned" types merged into "Other").
