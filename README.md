# Seven-day trial batches for calibrating 28-day concrete strength predictions

Code, data and results for the manuscript

> Tan F., Liu R., Sun G., Xiao Z., Yan R., Shi J. *Using seven-day trial batches to calibrate 28-day strength predictions for untested concrete mixtures.* Submitted.

The study asks how seven-day results from a few trial batches can correct data-driven 28-day strength predictions for mixtures that have not been tested. It covers three parts:

- **Theory.** It derives the expected error of such a correction when the tested mixtures leave the prediction set.
- **Development.** Corrections were developed on a literature database and three external datasets.
- **Locked evaluation.** A frozen correction was evaluated once on 21 studies published from August 2025 onwards, which were collected after the model, the correction and the scoring code had been locked.

## Quick check (about one minute)

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python code/verify_results.py      # main results of the locked evaluation + Proposition 1
python code/early_value.py         # worked example of the fourth-trial estimator (standard library only)
python code/make_figures.py        # regenerates Figs. 1-4 from the archived results
```

`verify_results.py` performs three checks:

- it recomputes the study-weighted MSEs (172.25, 63.87 and 55.97 MPa² for B0, B1b and the linear correction) from the per-study losses;
- it repeats the study bootstrap and the Holm adjustment;
- it verifies the finite-population risk identity (Proposition 1) by exhaustive enumeration.

The original bootstrap used a SHA-256-keyed generator. Its intervals and p-values are therefore reproduced up to Monte Carlo error, while the point estimates match exactly.

Set `PYTHONHASHSEED=0` before running any analysis script. The archived runs used Python 3.12.10, and the exact package versions are listed in `logs/versions.txt`.

The model fits depend slightly on the versions of NumPy, SciPy and scikit-learn. To reproduce the archived numbers exactly, use Python 3.12 and `pip install -r requirements-exact.txt`. With other versions the development results differ slightly. In our check with NumPy 2.4 and scikit-learn 1.9 on Python 3.11, experiment E3 changed by a median of 0.14%, and by up to about 10% for small differences between methods. The locked evaluation is not affected, because its per-study losses are archived.

## Repository layout

```
PREREG_v11.md, PREREG_v11_1.md     historical protocols (locally hashed; .sha256 files alongside)
PREREG_v11_1_ERRATUM.md            corrections to statements in the v11.1 amendment
PREREG_v11_2.md                    protocol of the locked evaluation (frozen before data collection)
EVIDENCE_LEVELS.md                 which results are confirmatory, exploratory or descriptive
code_repro/                        historical experiments E0-E7 (development stage)
code/                              post-hoc analyses, freezing, literature retrieval and locked scoring
data/                              harmonised datasets, new-study data, frozen model
results/                           all numerical results (JSON) used in the paper
figures/                           Figs. 1-4 of the manuscript (PNG and PDF)
logs/                              run timing, package versions, hashes of the locked run
```

## How the paper maps onto the files

| Manuscript | Script(s) | Result file(s) |
| --- | --- | --- |
| Table 3, Fig. 1: locked evaluation in 21 new studies | `code/lock_D.py`, `code/d_eval.py` | `results/d_confirmatory.json`, `results/d_qc.json` |
| Table 4, Fig. 2: MSE by method and population | `code_repro/exp_e2_main_benchmark.py`, `code_repro/exp_v11_1_e2_e5.py`, `code/c_bccd.py`, `code/c_external.py` | `results/e2_main_benchmark.json`, `results/v11_1_e2_main_benchmark.json`, `results/c_bccd.json`, `results/c_external.json` |
| Table 5: historical prespecified tests | `code_repro/exp_e2_main_benchmark.py`, `code_repro/exp_e4_external_and_structural.py`, `code_repro/audit_v11.py` | `results/audit_v11.json`, `results/e4_external_validation.json` |
| Section 4.3: parallel/perpendicular decomposition, 28-day audit | `code/c_external.py`, `code/a_b4.py` | `results/c_external.json`, `results/a_b4.json` |
| Section 4.4, Fig. 3a: analytic risk $A + W/k$ | `code/transfer.py`, `code/readout.py` | `results/readout.json` |
| Section 4.5, Fig. 3b-c: value of a fourth trial | `code/marginal.py`, `code/audit_core.py` | `results/marginal.json`, `results/audit_core.json` |
| Section 4.6, Table 6, Fig. 4: correlations and test-age allocation | `code_repro/exp_e1_crossage_structure.py`, `code/c_trends.py`, `code/c_allocation.py` | `results/e1_crossage_structure.json`, `results/c_trends.json`, `results/c_allocation.json` |
| Supplementary S6, S8, S9 | `code_repro/exp_e0_repro_and_fix.py`, `exp_e3_joint_design.py`, `exp_e6_robustness.py`, `exp_e7_posthoc_diagnostics.py`, `exp_v11_1_e3_e4_e4b.py`, `code/c_external.py` | `results/e0_repro_fix.json`, `e3_joint_design.json`, `e5_uncertainty.json`, `e6_robustness.json`, `e7_*.json`, `v11_1_*.json`, `c_e4b.json` |
| Frozen model and correction | `code/freeze_models.py` | `data/models_bccd.pkl`, `data/frozen_manifest.json`, `results/c_frozen.json` |

## Re-running the development analyses

The historical experiments read `data/harmonized.csv` and share one set of study-wise cross-validation fits. Build that set first. Expect a few minutes to about half an hour per script on a desktop computer.

```bash
python code_repro/build_outer_cache.py      # 20 x 5 study-wise outer fits -> results/cache_outer_20x5.pkl
python code_repro/build_cahm_g_cache.py     # companion fits for the global model G
python code_repro/exp_e1_crossage_structure.py
python code_repro/exp_e2_main_benchmark.py
python code_repro/exp_e3_joint_design.py
# ... remaining exp_*.py scripts, then the post-hoc analyses in code/ (c_bccd.py, c_external.py, ...)
```

The caches are not committed because they are large and can be regenerated.

Three groups of scripts cannot be run from this repository alone:

- `code/run_A.py`, `compare_A.py`, `finish_ab.py` and `continue_AC.py` documented an independent re-run of the original development tree, so they expect the original project layout and the raw BCCD release.
- The literature retrieval scripts (`search_literature.py`, `scan_oa.py`, `more_oa.py`, `open_tables.py`, `primary.py`, `merge_d.py`) record how the new studies were found and extracted. Third-party full texts are not redistributed.
- `code/lock_D.py` and `code/d_eval.py` are the one-time locking and scoring entry points. They are kept as a record, and `d_eval.py` refuses to score twice.

The historical scripts are kept as they were run. Their comments and some result keys use labels from the development stage, for example "blind" external validation and the model name "CAHM". The manuscript does not adopt these labels. External results inspected during development are not blind, and `EVIDENCE_LEVELS.md` and the erratum give the correct status of each result.

## Data

| File | Content |
| --- | --- |
| `data/harmonized.csv` | BCCD (8,441 records before UCI de-duplication) and UCI (1,030 records), harmonised to common units and predictors |
| `data/raw_exclusions.json` | records removed by the screening and de-duplication steps |
| `data/ext_gxrb.csv`, `data/ext_usdot.csv` | harmonised external datasets |
| `data/holdout_public.csv` | the 21 new studies: 492 age records of 246 mixtures, with DOI, table and page for each value; values of three sources are withheld (see `DATA_LICENSES.md`) |
| `data/holdout_inventory.csv`, `data/screen_*.csv` | all 1,198 screened records with inclusion decisions and reasons |
| `data/qc_*.md`, `data/extraction_schema.md` | extraction rules and source-review notes |
| `data/frozen_manifest.json`, `data/models_bccd.pkl` | the frozen model, with the hashes recorded before data collection |

The data are derived from third-party sources and keep their original licences. In particular, the BCCD-derived files are for non-commercial use only. See `DATA_LICENSES.md`.

## Licence

The code is released under the MIT licence (`LICENSE`). The data licences are listed in `DATA_LICENSES.md`.
