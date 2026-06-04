# Signal-Detection IRT for AI Evaluation on Success-vs-Multi-Failure Tasks

Companion code for the CS321M Spring 2026 final project by Luna Lyu and
Lezhi (Carrie) Tan.

This repository implements a hierarchical signal-detection-theory
item-response model (SDT–IRT) for AI evaluation tasks with an
asymmetric label structure: a privileged "success" class and a
heterogeneous set of failure subtypes that can co-occur in a single
input. Concrete instances include multi-label chest-x-ray diagnosis,
multimodal-LLM object hallucination, and vision–language error
detection in biomedical lab automation.

The model is built as a nested sequence M1 ⊂ M2 ⊂ M3 selectable by
WAIC:

- **M1**: hierarchical multidim 2PL on per-flag accuracy, with
  `θ_det_{m,c} = α_m + δ_{m,c}` (per-subtype detection ability
  decomposed into a model-level scalar plus a subtype-specific
  deviation).
- **M2**: signal-detection likelihood that adds a per-model decision
  criterion `θ_crit_m`, separating detection ability from operating
  point.
- **M3**: adds a per-model cascade parameter `Δ_m`, capturing the
  tendency to over-flag subtype `c` when an unrelated subtype is
  present in the same input.

Together with an A/B/C-stratified dataset design (Stratum A = clean,
Stratum B = single failure, Stratum C = multi-failure), the model
supports three operational questions:

- **Q1**: does the model detect any failure at all?
- **Q2**: when it flags, does it identify the correct subtype?
- **Q3**: per subtype, how well does it detect that subtype against a
  realistic negative pool?

The full write-up is `report/report.pdf`.

## Repository structure

```
labos/                                  active library
├── simulation/
│   ├── skills.py                       hierarchical ability vectors (α + δ)
│   ├── judges.py                       logistic-temperature noise utilities
│   └── benchmark.py                    A/B/C strata, SDT-IRT DGP, empirical metrics
├── estimators/
│   ├── irt_sdt.py                      SDT-IRT estimator with fit_mode ∈ {M1, M2, M3}
│   └── irt_multidim.py                 legacy multidim 2PL IRT (accuracy baseline)
└── metrics/                            Spearman, Kendall, calibration, recovery
experiments/
├── e1_f1_prevalence.py                 F1 vs π (closed-form sweep)
├── e2_f1_confound.py                   F1 vs SDT-IRT on four archetype models
├── e3_sample_size.py                   empirical SE of recall/FPR vs (n_B, n_A)
├── e4_cascade_power.py                 cascade-detection power vs n_C
└── e5_chestxray_validation.py          real NIH ChestX-ray14 + TorchXrayVision
scripts/
├── quickstart.py                       runs E1–E4 quickly + renders figures
├── run_all.py                          full-sweep version (longer)
└── figures.py                          renders publication figures from CSVs
report/
├── report.tex                          manuscript (NeurIPS 2026 [final,main])
├── references.bib
└── report.pdf
tests/                                  pytest unit tests
results/                                CSV outputs (small)
figures/                                PNG + PDF figures
```

## Installation

```bash
git clone <this-repo-url>
cd Final_Project
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

Python 3.10+, PyMC 5.16, NumPy 1.26 are pinned in `requirements.txt`
because PyMC's pytensor backend and NumPy 2 do not yet coexist.

## Quickstart

```bash
python scripts/quickstart.py          # ~3–7 min on a laptop
```

This runs miniature versions of E1–E4 and regenerates every figure
in `report/`. CSVs land in `results/`, figures in `figures/`.

## Full sweep

```bash
python scripts/run_all.py             # several hours; PyMC HMC dominates
```

| Script                                   | Produces                                                 |
|------------------------------------------|----------------------------------------------------------|
| `experiments/e1_f1_prevalence.py`        | Figure 1 — F1 prevalence dependence                      |
| `experiments/e2_f1_confound.py`          | Figure 2 — F1 / criterion confound, recall@5%FPR fix     |
| `experiments/e3_sample_size.py`          | Figure 3 — recall and FPR SE vs Stratum A/B sizes        |
| `experiments/e4_cascade_power.py`        | Figure 4 — Kendall's τ on cascade vs Stratum C size      |
| `experiments/e5_chestxray_validation.py` | Figure 5 — real CheXNet predictions; WAIC across M1–M3   |

## E5: chest-x-ray validation (NIH ChestX-ray14)

The chest-x-ray validation requires downloading NIH ChestX-ray14
images and labels separately — they are not redistributed here:

1. Download images and `Data_Entry_2017.csv` (renamed
   `nih_labels.csv` in this repo) from
   <https://nihcc.app.box.com/v/ChestXray-NIHCC>. A 10k-image subset
   is sufficient; ~3.6 GB.
2. Place files under `data/images/` and `data/nih_labels.csv`.
3. Run inference + fit:

   ```bash
   python -m experiments.e5_chestxray_validation --real
   ```

   Inference is cached in
   `results/e5_chestxray_real_inference.npz` so subsequent re-fits
   skip the ~45 minutes of TorchXrayVision inference.

## Reporting protocol

For each candidate model, the protocol of `report.pdf` §7 recommends
reporting, per (model, subtype):

1. Per-subtype recall `r_{m,c}` with 95% credible intervals
2. Per-subtype clean-pool FPR `f_{m,c}^clean`
3. Cascade-shift `Δ_m` (positive = cascade hallucination present)
4. **Counterfactual recall at 5% FPR** — cross-model headline metric
5. SDT–IRT F1 at the deployment prevalence (with `π` stated)
6. Empirical macro-F1 (audit number, with benchmark prevalence stated)

## Recommended data-collection protocol

For the planned VLM lab-automation benchmark with `C = 6` AutoBio
primitives, the simulation budget (E3 + E4) and the chest-x-ray
validation together suggest:

- Stratum A (clean): ~100 items
- Stratum B (single failure): ~30 per subtype = ~180 items
- Stratum C (multi-failure): ~40 items with 2–3 co-occurring subtypes
- **Total: ~320 items**, queried as one binary question per (item, subtype) pair

See `report/report.pdf` §5.5 and §7 for the derivation.

## Tests

```bash
pytest -q
```

## License

MIT for code.

## Acknowledgments

AutoBio primitive categories (transfer, combination, measurement,
conditioning, preservation, separation) are adopted from Lan et al.
2025. Claude (Anthropic) assisted with LaTeX editing and code
scaffolding; the research idea, model design, experiments, and
analyses are the authors' own.
