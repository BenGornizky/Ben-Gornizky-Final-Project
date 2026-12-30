# Stock Market Trend Prediction Using ML Models with Psychological Factors

M.Sc. final project, Intelligent Systems, Afeka College of Engineering.
Student: Ben Gornizky. Supervisor: Dr. Ami Hauptman.

The project combines a LightGBM classifier, strongly typed genetic programming (DEAP) and a hybrid filter, and tests whether psychological signals (VIX, CNN Fear & Greed, FinBERT news sentiment, Google Trends, Wikipedia page views, tweet sentiment) improve 5-day trend prediction for ten large US stocks (2013-2023). Evaluation uses an expanding walk-forward with a 21-day embargo, transaction costs, several random seeds, paired tests across stocks and exposure-matched placebo strategies.

## Main findings

- No active strategy beats buy-and-hold. With the larger GP setting (200 x 30, five seeds) the mean Sharpe ratios are GP 0.43, ML 0.38, hybrid 0.20 and buy-and-hold 0.73.
- Placebo tests show no measurable timing skill for the ML classifier. The GP timing hint and the VIX contribution seen in a reduced run did not replicate in the larger run.
- No psychological signal adds a significant, robust gain. Other horizons, a regression formulation, pooled models for stock clusters and other model families (Random Forest, tuned LightGBM, LSTM, Transformer, three seeds) do not change the picture.
- A look-ahead error in the original cup-and-handle detector was found and fixed; without it the pattern shows no edge.

With ten stocks the tests have limited power: a non-significant result means that no effect was detected, not that the effect is zero.

## Contents

| Path | What it is |
|---|---|
| `Final_Thesis.pdf` / `.docx` | Final report |
| `Interim_Report_Draft.pdf` / `.docx` | Interim (progress) report |
| `Poster.pdf` / `.pptx` | Project poster |
| `project_code/` | The `hybrid` Python package: data, features, labels, models, GP, backtest, tests ([README](project_code/README.md)) |
| `analysis_scripts/` | Experiment, evaluation and figure scripts, and the builders of the documents above ([README](analysis_scripts/README.md)) |
| `results/` | Result files (JSON) and figures used in the reports |

## Reproducing

Setup and the full command list are in [`analysis_scripts/README.md`](analysis_scripts/README.md). In short:

```bash
cd project_code && uv sync --extra deep --extra docs   # Python 3.11 environment
uv run pytest -q                               # 38 tests, including no-look-ahead checks
cd ../analysis_scripts && npm install          # docx package for the report builders
```

Raw and processed market, news and social data are not stored in the repository (size and licensing). The data scripts in `analysis_scripts/README.md`, section 1, download or rebuild them. The saved result files in `results/` are enough to rebuild the reports.
