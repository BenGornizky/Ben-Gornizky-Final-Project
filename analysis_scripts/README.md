# Analysis scripts: thesis experiments and documents

These scripts produce every result, table and figure of the thesis. They use the package in `../project_code` (installed in `../project_code/.venv`) and write to `../results/`.

## Setup

```bash
cd ../project_code
uv sync --extra deep          # Python 3.11 environment (PyTorch, Transformers for FinBERT / LSTM)
cd ../analysis_scripts
npm install                   # docx package for the Word builders
```

`PY` below means `../project_code/.venv/Scripts/python.exe -I`, run from `../project_code` (the scripts use paths relative to it). On Windows the console may use cp1252; if a print fails on a non-ASCII path, run without `-I` and set `PYTHONIOENCODING=utf-8` (`-I` ignores environment variables).

**Hebrew folder name:** `uv sync` writes an editable-install `.pth` file with the full project path. If the project lives under a non-ASCII folder, Python cannot read it and `import hybrid` fails. Either move the project to an ASCII path, or rewrite `.venv/Lib/site-packages/_hybrid*.pth` with the 8.3 short path of `project_code/src` (`dir /x` shows it).

## 1. Data

```bash
PY scripts/00_snapshot_data.py                 # prices, VIX, Fear & Greed (package script)
PY scripts/01_build_features.py                # 126 features + labels per stock
PY ../analysis_scripts/fetch_fnspid.py data/raw/news/fnspid_10.csv
PY ../analysis_scripts/finbert_score.py data/processed/news data/raw/news/fnspid_10.csv data/raw/news/fnspid_nasdaq_10.csv
PY ../analysis_scripts/fetch_attention.py data/raw/attention          # Wikipedia + Google Trends
PY ../analysis_scripts/fetch_tweets.py data/raw/social/tweets_vader.parquet
PY ../analysis_scripts/build_attention.py data/raw/attention data/raw/social/tweets_vader.parquet data/processed/attention
PY ../analysis_scripts/check_attention_causality.py data/raw/attention data/raw/social/tweets_vader.parquet data/processed/attention <tmp_dir>
```

## 2. Walk-forward runs (one process per seed; each writes `<out>/oos_store.pkl`)

```bash
PY ../analysis_scripts/multiseed3.py ../results/raw_runs/results3/s1 1                     # reduced GP (60 x 15)
PY ../analysis_scripts/merge3.py ../results/raw_runs/results3                              # merge seeds
PY ../analysis_scripts/multiseed_ablation.py ../results/raw_runs/abl_no_psych/s1 1 no_psych
PY ../analysis_scripts/multiseed_ablation.py ../results/raw_runs/abl_no_external/s1 1 no_external
PY ../analysis_scripts/multiseed_scaled.py ../results/raw_runs/large_none/s1 1 none 200 30   # larger GP, seeds 1-5
PY ../analysis_scripts/multiseed_scaled.py ../results/raw_runs/large_no_external/s1 1 no_external 200 30
PY ../analysis_scripts/multiseed_extra.py ../results/raw_runs/news/s1 1 data/processed/news news_sent_5
PY ../analysis_scripts/multiseed_extra.py ../results/raw_runs/social/s1 1 data/processed/attention wiki_abn,trends_abn,tw_sent5
PY ../analysis_scripts/ml_horizons.py ../results/horizons.json 1
PY ../analysis_scripts/ml_models.py ../results/ml_models.json 1
```

Repeat the per-seed commands for seeds 2 and 3 (5 for the larger GP) and merge with `merge3.py`.

## 3. Evaluation (reads only saved out-of-sample outputs)

```bash
PY ../analysis_scripts/eval_variants.py ../results/raw_runs/results3      # decision rules, lags, paired tests
PY ../analysis_scripts/skill.py ../results/raw_runs/results3 [combos]      # placebo tests, classifier metrics
PY ../analysis_scripts/extra_metrics.py ../results/raw_runs/results3       # regimes, fear, complexity
PY ../analysis_scripts/portfolio_ensemble.py ../results/raw_runs/results3  # union / soft vote, portfolios
PY ../analysis_scripts/ablation_compare.py ../results/raw_runs [large]
PY ../analysis_scripts/extra_compare.py ../results/raw_runs/results3/oos_store.pkl ../results/raw_runs/news with_news ../results/raw_runs/news_ablation.json
PY ../analysis_scripts/extra_compare.py ../results/raw_runs/results3/oos_store.pkl ../results/raw_runs/social with_social ../results/raw_runs/social_ablation.json
PY ../analysis_scripts/clustering.py ../results/horizons.json ../results/clustering.json
PY ../analysis_scripts/cup_handle_study.py <old_patterns.py> src/hybrid/evaluation/patterns.py data/processed/full ../results/cup_handle.json
bash ../analysis_scripts/post_large.sh                                     # all of the above for the larger GP run
PY ../analysis_scripts/figs3.py ../results/raw_runs/results3               # per-stock and equity figures
PY ../analysis_scripts/figs_final.py ../results/raw_runs
PY ../analysis_scripts/fig_arch_final.py ../results/raw_runs/figs_final
```

**Decision rule:** the thesis's main ML rule, P(Up) > P(Down), is applied in these evaluation scripts. The package's own runner (`hybrid.combine`, `scripts/03_run_experiment.py`) keeps the original P(Up) > 0.5 rule; both are reported in the thesis (Section 5.3).

## 4. Documents (run from this folder)

```bash
node build_final.js ../Final_Thesis.docx ../results/raw_runs
node build_report.js ../Interim_Report_Draft.docx ../results/raw_runs/results3
../project_code/.venv/Scripts/python.exe -I build_deck.py templates/deck.pptx ../results/raw_runs ../results ../Defense_Presentation.pptx
../project_code/.venv/Scripts/python.exe -I build_poster.py templates/poster.pptx ../results/raw_runs ../results ../Poster.pptx
```

After building the .docx files, open them in Word and update fields (table of contents, lists of figures and tables, page references), or export to PDF from Word.

`templates/` holds the college templates (from the college zip). `archive/` holds one-off scripts from earlier stages of the work; they are not part of the pipeline.
