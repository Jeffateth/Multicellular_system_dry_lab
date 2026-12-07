# Group 5 · Growth signals and nutrients in differentiating stem cells

MCS 2026 group project. We treated differentiating human naive stem cells (HNES1) with eight compounds that act on the PI3K → AKT → mTOR pathway or supply nutrients, and asked how they change p-AKT, p-S6 and the cell-type mix over 84 hours.

| Treatment | Action |
| --- | --- |
| IGF, UCL-TRO-1938 | Stimulate the pathway (IGF receptor, PI3Kα) |
| Wortmannin, MK-2206, INK128, PF-4708671 | Inhibit PI3K, AKT, mTORC1/2, S6K1 |
| Glucose, MEM AA | Add nutrients |
| DMSO (reference), PBS | Controls |

**Findings**

1. MK-2206 and INK128 clearly lower p-S6; the other treatments do not, once timepoints are pooled. No treatment clearly changes p-AKT.
2. MK-2206, INK128 and PF-4708671 lower the share and the number of hypoblast-labelled cells (the cells that would form the yolk sac). This holds across nine labelling settings.
3. p-S6 is lower within every cell type with MK-2206 and INK128, so the changed cell-type mix alone cannot explain it.

**Pd17** (a ninth compound; its target still needs to be confirmed) is included in the data tables, the main figures of sections B to D and the grids in `figures/presentation/`. The statistics, label checks, supplement and text cover the eight perturbations above.

## Run it

```bash
pip install -r requirements.txt
jupyter lab group_signaling.ipynb
```

The notebook runs on a laptop in seconds and only needs the well-level tables in `group_signaling_data/`.

## What's here

| Path | Content |
| --- | --- |
| `group_signaling.ipynb` | The analysis: p-AKT and p-S6 over time, FOXO and receptor levels, cell types, tests, labelling checks, methods, supplementary figures |
| `group_signaling_data/well_signaling_expanded.csv` | Mean of each course signaling marker per well (the notebook uses six) |
| `group_signaling_data/well_cell_types.csv` | Cell count, share of each cell type, and p-S6 / FOXO1 inside each type, per well |
| `group_signaling_data/well_cell_size.csv` | Cell area, crowding and crowding-adjusted area per well and cell type |
| `group_signaling_data/sensitivity/` | Hypoblast results under nine labelling settings |
| `group_signaling_data/*.py` | Scripts that build these tables from the course's cell-level data |
| `figures/presentation/` | Slide figures, including the hypothesis and observed-result grids |

## Rebuilding the tables (optional)

The scripts need the course files `mcs2026_intensity.h5ad` and `mcs2026_controls.h5ad`. By default they read a `data/` folder in the repository root (ignored by git), otherwise `/cluster/project/mcsliberali/data_mcs_2026/` on Euler; `--data` / `--input` override this. Each runs in about a minute on a laptop.

```bash
pip install -r requirements-rebuild.txt
python group_signaling_data/export_signaling.py --input /path/to/mcs2026_intensity.h5ad
python group_signaling_data/export_cell_types.py --data /path/to/data_folder
python group_signaling_data/sensitivity/run_sensitivity.py
```

Leiden clustering can differ slightly between library versions, so rerun all three scripts together.
