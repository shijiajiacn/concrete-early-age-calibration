# Data sources and licences

The code in this repository is released under the MIT licence (see `LICENSE`).
The data files are derived from third-party sources and remain subject to the
licences of those sources. Please cite the original sources when reusing them.

| File | Derived from | Licence of the source |
| --- | --- | --- |
| `data/harmonized.csv` | Blended Cement Concrete Database (BCCD), Li et al., Zenodo, https://doi.org/10.5281/zenodo.18080351; UCI Concrete Compressive Strength, https://doi.org/10.24432/C5PK67 | BCCD: CC BY-NC 4.0 (non-commercial use only). UCI: CC BY 4.0. The combined file is therefore distributed under CC BY-NC 4.0. |
| `data/raw_exclusions.json` | BCCD screening record | CC BY-NC 4.0 |
| `data/ext_gxrb.csv` | Mendeley Data, https://doi.org/10.17632/zrsbhndz9f.1 | CC BY 4.0 |
| `data/ext_usdot.csv` | Mendeley Data, https://doi.org/10.17632/pz38ys9pdx.1 | CC BY 4.0 |
| `data/holdout_public.csv` | 21 published studies, listed in Table S1a and references R1-R21 of the Supplementary material | See below |
| `data/models_bccd.pkl` | Frozen base model trained on BCCD | Non-commercial use, as for BCCD |

## New-study data (`data/holdout_public.csv`)

Values were transcribed from the tables of 16 open-access articles and 5 open
data releases. Each row records the DOI, table and page from which it was taken.
All but three sources are published under CC BY 4.0. For the following three
sources, the numerical values are withheld in the public file and only the
identifiers and source locators are given:

| Study | Source | Reason |
| --- | --- | --- |
| S04 | https://doi.org/10.1186/s40069-026-00945-x | Article licensed CC BY-NC-ND 4.0 |
| S06 | https://doi.org/10.17632/gz6xh68z3x.1 | Repository record lists embargoed access |
| S21 | https://doi.org/10.5281/zenodo.24014199 | Record lists an In Copyright rights statement in addition to CC BY 4.0 |

The values can be re-extracted from the cited tables. The per-study results in
`results/d_confirmatory.json` cover all 21 studies, so the locked evaluation can
be checked without the withheld values (`code/verify_results.py`). The SHA-256
of the complete file used for scoring is recorded in `results/d_qc.json` and
`logs/d_result.sha256`.
