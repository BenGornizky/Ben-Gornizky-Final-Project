"""Poster from the college template (the template is stored at 0.224 scale: '66 pt' = 14.8 pt,
'minimum 36 pt' = 8.07 pt). Numbers from the result files.
Usage: build_poster.py <poster_template.pptx> <raw_runs_dir> <results_dir> <out.pptx>"""
import json
import sys
from pathlib import Path

from pptx import Presentation
from pptx.util import Cm, Pt

TPL, RAW, RES, OUT = map(Path, sys.argv[1:5])
J = lambda p: json.loads(p.read_text()) if p.exists() else None
V = J(RAW / "large_none" / "variants.json") or J(RAW / "results3" / "variants.json")
K = J(RAW / "large_none" / "skill.json") or J(RAW / "results3" / "skill.json")
A = J(RAW / "results3" / "ablation.json")
AL = J(RAW / "large_ablation.json") or A
CH = J(RAW / "results3" / "cup_handle.json")
MM, NW = (J(RES / "ml_models_3seeds.json") or J(RES / "ml_models.json")), J(RAW / "news_ablation.json")
ML1, GP, HY1, BH = "ML (P_up>P_down)", "GP", "Hybrid (P_up>P_down & GP)", "Buy & hold"
L = V["lag1"]
BODY, HEAD = Pt(8.2), Pt(9.86)

prs = Presentation(TPL)
s = prs.slides[0]
by = {}
for sh in s.shapes:
    if sh.has_text_frame:
        by.setdefault(sh.name, []).append(sh)


def put(shape, lines, size=BODY, bold_first=False):
    tf = shape.text_frame
    tf.word_wrap = True
    tf.clear()
    for i, ln in enumerate(lines):
        par = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        r = par.add_run()
        r.text = ln
        r.font.size = size
        r.font.name = "Calibri"
        r.font.bold = bold_first and i == 0


def fit(shape, top, height):
    shape.top, shape.height = Cm(top), Cm(height)


put(by["TextBox 3"][0], ["Stock Market Trend Prediction Using ML Models with Psychological Factors"], Pt(14.79), True)
put(by["TextBox 6"][0], ["Ben Gornizky", "Supervisor: Dr. Ami Hauptman"], Pt(9.86), True)
put(by["TextBox 9"][0], ["Data: Yahoo Finance prices, CBOE VIX, CNN Fear & Greed, FNSPID news, Google Trends, Wikipedia, tweets. Code and reproduction instructions are included with the thesis."], Pt(8.07))

vx = A["no_external"]["GP_full_minus"]
vxl = AL["no_external"]["GP_full_minus"]
put(by["TextBox 43"][0], [
    "Prices reflect investor psychology as well as fundamentals. ML models capture non-linear patterns but are opaque; genetic programming (GP) evolves short, readable trading rules.",
])
put(by["TextBox 53"][0], [
    "Can a hybrid of ML and GP, using technical and psychological indicators (VIX, behavioural statistics, news, search and social media), predict 5-day stock trends better than ML alone, net of costs and interpretably?",
])
put(by["TextBox 49"][0], [
    "- 10 U.S. large caps, 2013-2023; 126 features per stock",
    "- LightGBM (Up/Neutral/Down) + strongly typed GP rule; hybrid = both long",
    "- Walk-forward, 21-day embargo, costs 10 bps, 38 automated tests incl. no-look-ahead",
    "- Placebo baselines (timing shift, exposure-matched random), ablation",
])
put(by["TextBox 75"][0], [
    f"Sharpe (net, 2016-2023): GP {L[GP]['sharpe']:.2f} | ML {L[ML1]['sharpe']:.2f} | hybrid {L[HY1]['sharpe']:.2f} | buy & hold {L[BH]['sharpe']:.2f}. "
    f"ML and hybrid perform at placebo level (AUC {K['classifier']['auc_up']:.3f}).",
])
put(by["TextBox 76"][0], [
    "- The hybrid does not beat ML; nothing beats buy-and-hold",
    f"- VIX helped GP in the reduced run (+{vx['diff']:.2f}, p = {vx['p_wilcoxon']:.3f}) but not with a larger GP and 5 seeds (+{vxl['diff']:.2f}, p = {vxl['p_wilcoxon']:.2f})",
    "- News (FinBERT), Google Trends, Wikipedia, tweets: no gain",
    "- " + ("Tuned LightGBM, RF, LSTM, Transformer: also at chance" if MM else "Other horizons and pooled models: also at chance"),
    f"- Cup-and-handle: p = {CH['old_leaky']['p']:.3f} with a look-ahead bug, {CH['fixed']['p']:.2f} after the fix",
    "- Lesson: test every result against an exposure-matched placebo",
])

# layout of free-text boxes and figures (cm, slide 33.87 x 19.05)
fit(by["TextBox 43"][0], 4.5, 1.3)
b9, b43 = by["TextBox 9"][0], by["TextBox 43"][0]
b9.left, b9.width = b43.left, b43.width
fit(b9, 5.75, 1.0)
fit(by["TextBox 53"][0], 7.7, 2.9)
fit(by["TextBox 49"][0], 11.9, 1.9)
s.shapes.add_picture(str(RAW / "figs_final" / "fig_arch.png"), Cm(6.6), Cm(13.85), width=Cm(8.9))
fit(by["TextBox 75"][0], 2.8, 1.2)
s.shapes.add_picture(str(RAW / "figs_final" / "fig_headline.png"), Cm(17.4), Cm(4.05), width=Cm(4.6))
s.shapes.add_picture(str(RAW / "figs_final" / "fig_placebo.png"), Cm(22.1), Cm(4.25), width=Cm(6.3))
fit(by["TextBox 76"][0], 10.1, 3.2)
s.shapes.add_picture(str(RAW / "figs_final" / "fig_ablation.png"), Cm(19.3), Cm(13.4), width=Cm(6.8))
prs.save(OUT)
print("poster ->", OUT)
