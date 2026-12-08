# Overlap benchmark of the `schedule-network` preselection

Reproduces the study summarised in `result_page.html` (and in the workspace
note `OVERLAP_CONTEXT.md`).

| file | role |
|---|---|
| `variants.py` | every preselection compared: `default` (= production `preselect`), the previous definitions (`old`, `current`, `tile`) and the trials |
| `bench.py` | preselection-only benchmark on toy square-FoV missions, Rubin+ZTF and TAROT grids (no observability); scores E, C, S |
| `bench_mip.py` | end-to-end `m4opt schedule-network` runs (visibility, slews, CPLEX) scored on the final schedules |
| `plot_case.py` | map of one preselection: coverage, reachable and structural holes |
| `make_figures.py` | figures and tables of the result page |
| `results/` | CSV outputs used in the result page |

Sky maps are read from `$M4OPT_SKYMAPS` (default: `../../../skymaps`).

```sh
python bench.py run --tag baseline --split tune --families toy --baselines
python bench.py run --tag final --split val --families toy rubin_ztf tarot --variants default:1
python bench_mip.py run --tag mip_tarot --split tune,val --networks tarot
python bench.py summary results/final_val_n256.csv
```

Metrics, at fixed `max_fields`:
- E = P_union / P_union(plain greedy, w = 0)
- C = P_union / (P_union + reachable hole mass), holes = uncovered pixels of
  the morphological closure of the covered area (radius half the smallest
  field), reachable = inside some candidate
- S = E · C
