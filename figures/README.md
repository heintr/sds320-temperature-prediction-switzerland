# Figures

The original project figures (`00_...` to `10_...`) are produced by the three project notebooks.

The additional `report_*.png` files are simplified, publication-ready variants used for the final report/presentation. They are regenerated entirely from the compact CSV outputs in `results/` by:

```bash
python scripts/make_report_figures.py
```

Generated files:

- `report_workflow.png` — compact end-to-end workflow and temporal split
- `report_model_comparison_2024.png` — human-readable final-test model comparison
- `report_spatial_mae_2024.png` — projected LV95 spatial error map with orientation labels and a 100 km scale bar
- `report_spatial_diagnostics_2024.png` — combined full-width report panel: per-cell spatial MAE plus elevation-band mean MAE and cell counts
- `report_elevation_bins_2024.png` — binned mean error by elevation, including cell counts
- `report_tigge_daily_error.png` — daily ECMWF/ML/persistence benchmark with the three rapid-change ML misses annotated

These plots use only saved project outputs, so no raw MeteoSwiss or TIGGE downloads are required to regenerate them.
