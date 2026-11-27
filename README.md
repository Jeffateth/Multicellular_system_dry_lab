# Group 1 · Growth signals in differentiating stem cells

MCS 2026 group project. We blocked the PI3K → AKT → mTOR pathway in differentiating human naive stem cells (HNES1) with **MK-2206** (blocks AKT) or **INK128** (blocks mTOR), or boosted it with **IGF**, and asked what happens to the pathway signal and to the cell types over 84 hours.

**Findings**

1. Both inhibitors keep the pathway's output signal (p-S6) low; with INK128 the cells are also slightly smaller. IGF showed no clear effect.
2. Both inhibitors reduce the number of cells becoming hypoblast (the cells that form the yolk sac).
3. p-S6 falls inside every cell type, so it is not just a change in which cells are present.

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
| `scripts/` | The Euler scripts that made these tables from the course's cell-level data |

## Rebuilding the tables (optional, on Euler)

The scripts read the course data in `/cluster/project/mcsliberali/data_mcs_2026/` and write to `~/mcs_celltypes/`. Run them in this order with the course environment, e.g. as a Slurm job:

1. `ct_explore.py` clusters the control cells
2. `ct_refine.py` names the cell types and builds the per-well cell-type table
3. `ct_size.py` builds the cell-size table
4. `ct_umap.py` (optional) computes UMAP coordinates

The tables in `group_signaling_data/` were then tidied from these outputs (the "SOX17-only" and "Unassigned" types merged into "Other").
