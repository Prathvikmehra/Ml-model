# Process-Aware Programming Competency Assessment (ML Repo)

ML pipeline for: *Beyond Final Code: An Explainable Process-Aware Machine
Learning Framework for Programming Competency Assessment* (ICETAI).

**Methodology is frozen. See `PROTOCOL.md` — do not deviate without team
sign-off and a documented reason.**

## Data

Uses ProgSnap2 CodeWorkout F19 + S19 only. No custom telemetry, no browser
extension data, no synthetic data.

Datasets are distributed under a PSLC DataShop data use agreement and are
**not committed to this repo**. To reproduce:

1. Create an account: https://pslcdatashop.web.cmu.edu/login?Submit=Log+in
2. Download F19 + S19 from: https://pslcdatashop.web.cmu.edu/Files?datasetId=3458
3. Place under `data/raw/F19/` and `data/raw/S19/` matching the structure
   in `data/raw/F19/.structure` (already populated for F19).

## Setup

```bash
pip install -r requirements.txt
python src/stage1_validate.py --f19 data/raw/F19 --s19 data/raw/S19
```

Do not proceed past Stage 1 until it passes cleanly for both semesters.

## Repo structure

```
data/raw/           # gitignored — F19/S19 raw files (local only)
data/processed/     # gitignored — engineered feature tables
src/                # pipeline code, one file per protocol stage
notebooks/          # EDA and exploratory work only — nothing that
                     # produces a result the paper depends on;
                     # promote anything real into src/
results/            # metrics, figures, SHAP outputs, logs — versioned
                     # per experiment, see reproducibility checklist
tests/              # unit tests for feature engineering + splitting logic
PROTOCOL.md          # frozen research protocol — source of truth
```

## Rules (see PROTOCOL.md for full detail)

- No fabricated or hand-tuned "results." Every number in `results/` must
  be regenerable by running the pipeline.
- The held-out/cross-semester test data is never touched during
  development. See PROTOCOL.md Stage 9.
- No methodology changes after results are inspected. Tie-break rules
  are frozen in advance.
- Every experiment run must log: dataset version, random seed, feature
  strategy, model version, hyperparameters, metrics, statistical test
  results, SHAP config — see reproducibility checklist in PROTOCOL.md.
