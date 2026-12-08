# Class-pure sites

English | [中文](README.zh-CN.md)

Code and summary results for the manuscript

> **When the site predicts the diagnosis: evaluation and mitigation of site shortcuts in neuroimaging classifiers**
> Jincheng Hu, Ping Xie, Jiaxin Li, Sha Wang, Mengchen Liu, Guoqian Jiang (Yanshan University)

When every site in a multi-site study contributes participants of a single diagnosis (class-pure sites), the site predicts the label and subject-level cross-validation rewards models that learn it. The study tests three components on resting-state fMRI from ABIDE-I, ABIDE-II, ADHD-200 and SRPBS (autism, ADHD, depression and schizophrenia):

1. **Evaluation:** hold out whole sites, report the within-site AUC at held-out sites, and check the site-reversal AUC on held-back participants of the opposite diagnosis.
2. **Design:** recruit a few bridging participants of the missing diagnosis at each site, guided by the design coefficient *L*.
3. **Training:** train only on pairs of a case and a control from the same site (the within-site pairwise logistic loss, WSPL).

## Contents

| Path | What it holds |
|---|---|
| `*.py` | One script per experiment (see the table below); `*_report.py` writes the summary tables of that experiment |
| `tests/` | Tests for the steps that could fail silently: site roles, subject splits, label mapping. They read the subject rosters that `abide_class_pure_sites.py`, `abide2_prepare.py` and `adhd200_prepare.py` write, so run those first; the SRPBS test reads the SRPBS feature cache |
| `outputs/` | Result tables read by `paper_figures.py` and `paper_tables.py` |
| `paper/` | LaTeX sources, figures and PDFs of the manuscript and the Supplementary Information |

Code comments and docstrings are mostly in Chinese; function and variable names are in English.

The code and the result files use short names for designs and models:

| Short name | Meaning in the manuscript |
|---|---|
| P, B0 | class-pure training sites, and pooled training on them |
| M | mixed training sites |
| C0 | pooled training after cross-class bridging |
| S0 | pooled training after same-class additions |
| L3 | within-site pairwise logistic loss (WSPL) |
| L1 | logistic regression with one intercept per site |

## Experiments

| ID | Script | Content | Manuscript |
|---|---|---|---|
| T12A | `abide_class_pure_sites.py` | Class-pure (P) and mixed (M) designs on ABIDE-I, reverse set | Fig. 2 |
| T12B | `site_pair_validation.py` | Subject-level cross-validation and leave-site-pair-out (LSPO) estimates | Fig. 3 |
| T12C | `bridge_design.py` | Bridged designs, pooled training, ComBat | Fig. 5 |
| T12C2 | `same_class_control.py` | Same-class additions | Fig. 5 |
| T12D | `abide_robustness.py` | Quality-controlled pool, Harvard-Oxford atlas, BrainNetCNN | Supp. S7 |
| T13A, T13B | `within_site_pair_model.py`, `pair_estimator_confirmation.py` | WSPL and logistic regression with one intercept per site | Fig. 6 |
| T14A | `design_rule_baselines.py` | Budget allocation and the design coefficient *L* | Figs. 4d and 5c, Supp. S3 |
| T14B | `abide2_prepare.py`, `abide2_replication.py` | ABIDE-II | Figs. 2, 3, 5 and 6, Supp. S3 |
| T15A | `group_dro.py` | Group DRO with one group per site | Fig. 4d, Supp. S3 |
| T15B | `natural_pure_collections.py` | Collections that hold one diagnosis by origin (KUL_3, WashU) | Fig. 3c |
| T16A | `pair_ce_mixture.py` | Mixing the pooled loss into WSPL | Supp. S3 |
| T16B, T16C | `deep_pair_pilot.py`, `deep_abide1.py` | Frozen self-supervised encoder with linear heads; deep baselines | Supp. S6 |
| T17A | `adhd200_prepare.py`, `adhd200_replication.py` | ADHD-200 | Figs. 2, 3, 5 and 6, Supp. S3 |
| T18 | `supplementary_*.py` | Site probes, same-institution designs, corrected resampled tests | Figs. 5d and 6e, Supp. S3, S7 |
| T19 | `published_methods*.py` | Population GCN (Parisot et al.) and TPE-MIDA (Kunda et al.) | Fig. 4, Supp. S3, S7 |
| T20A | `partial_confounding.py` | Site-diagnosis imbalance with both classes present at every site | Fig. 7, Supp. S5 |
| T21 | `srpbs_preprocess.py`, `srpbs_features.py` | Preprocessing, quality control and connectivity features of SRPBS | Methods |
| T50 | `srpbs_replication.py` | SRPBS (MDD and SZ), control-only collections SWA and COI | Figs. 2, 3, 5 and 6, Supp. S4 |
| | `theory_a_check.py` | Monte Carlo check of the propositions (synthetic data) | Supp. S1 |

The criteria for each experiment were fixed before it was run (Supplementary Section S2). Some scripts record hashes of internal task descriptions (`docs/tasks/`, `AGENTS.md`) that are not part of this repository; remove those file names from the provenance hashes before re-running.

## Data

All four cohorts are public and are not redistributed here.

* **ABIDE-I:** Preprocessed Connectomes Project release (CPAC, band-pass filtered, no global signal regression), CC200 time series. Expected under `~/datasets_cache/ABIDE_PCP`.
* **ABIDE-II:** DCAN-processed release, Gordon parcellation plus subcortical regions, downloaded by `abide2_prepare.py`. Expected under `~/datasets_cache/ABIDE2_DCAN`.
* **ADHD-200:** Athena release, CC200 time series. Expected under `~/datasets_cache/ADHD200_Athena`.
* **SRPBS:** open release of the DecNef Project Brain Data Repository (https://bicr-resource.atr.jp/srpbsopen/). `srpbs_preprocess.py all` preprocesses the images and `srpbs_features.py review` flags registrations for visual review, whose outcome is entered in `outputs/T21/qc.csv`, and `srpbs_features.py finalize` applies the quality control and writes the CC200 connectivity features and the subject table that `srpbs_replication.py` reads. The path constants are at the top of each script.

Derived arrays are cached under `~/datasets_cache/ABIDE_derived` and `~/datasets_cache/ADHD200_derived`. Change the path constants at the top of `abide_class_pure_sites.py`, `abide_robustness.py`, `pair_estimator_confirmation.py`, `abide2_prepare.py`, `abide2_replication.py` and `adhd200_prepare.py` to use other locations.

ABIDE and ADHD-200 are shared under their own data use terms (ABIDE: CC BY-NC-SA 3.0). The SRPBS terms forbid redistribution of participant-level derivatives, so for SRPBS `outputs/T50/` holds only site-level summary tables (`summary_*.csv`) and results of each repeat (`repeat_metrics.csv`, `performance_estimates.csv`, `paired_repeat_differences.csv`), which contain no participant information. The two per-subject prediction files in `outputs/` (`T12A/predictions.csv`, `T13B/reference_predictions.csv`) keep only the rows used in the individual-score figure and contain subject IDs, site, label and model score, without phenotypic variables.

## Published methods

`published_methods.py` contains our implementations, written after the authors' repositories: a PyTorch port of the population GCN, and TPE-MIDA with a ridge classifier. Only `published_methods_fidelity.py`, which checks them against the published accuracies, needs the repositories themselves, expected under `~/external_code`:

| Method | Repository | Commit |
|---|---|---|
| Population GCN | https://github.com/parisots/population-gcn | `185e2f5` |
| Chebyshev GCN layers | https://github.com/parisots/gcn | `506ef57` |
| TPE-MIDA | https://github.com/kundaMwiza/fMRI-site-adaptation | `0a70cf8` |

## Reproducing the figures

```bash
pip install -r requirements.txt
python paper_figures.py      # writes Figs. 2-7 and the supplementary figures to paper/figures/ from outputs/
python paper_tables.py       # writes paper/tables/tests_en.tex
```

To rebuild the PDFs, create `paper/build/`, copy `refs.bib` into it and run in `paper/`: `pdflatex -output-directory=build main`, `bibtex main` inside `build/`, the same two steps for `supplement`, then `supplement`, `main`, `main` and `supplement`, so that the cross-references between the two documents resolve.

The experiments themselves need the data above; each script writes its outputs to `outputs/<ID>/`. Several experiments take hours.

## License

Code: MIT (see `LICENSE`). The data belong to the ABIDE, ADHD-200 and SRPBS projects and follow their terms.
