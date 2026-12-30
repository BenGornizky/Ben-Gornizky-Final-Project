#!/usr/bin/env bash
# Evaluate the larger GP run (200 x 30, 5 seeds) once all its seeds have finished.
set -e
D="$(cd "$(dirname "$0")/.." && pwd)"
PY=(".venv/Scripts/python.exe" -I)
cd "$D/project_code"
R="$D/results/raw_runs"
"${PY[@]}" ../analysis_scripts/merge3.py "$R/large_none"
"${PY[@]}" ../analysis_scripts/merge3.py "$R/large_no_external"
"${PY[@]}" ../analysis_scripts/eval_variants.py "$R/large_none" > "$R/large_none/eval.log"
"${PY[@]}" ../analysis_scripts/skill.py "$R/large_none" > "$R/large_none/skill.log"
"${PY[@]}" ../analysis_scripts/extra_metrics.py "$R/large_none" > "$R/large_none/extra.log"
"${PY[@]}" ../analysis_scripts/ablation_compare.py "$R" large > "$R/large_ablation.log"
"${PY[@]}" ../analysis_scripts/figs_final.py "$R"
echo POST_LARGE_DONE
