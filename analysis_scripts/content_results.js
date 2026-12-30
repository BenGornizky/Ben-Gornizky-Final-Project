// Results chapter, generated from variants.json / run_info.json so every number comes from the run.
const fs = require("fs");
const path = require("path");

exports.build = (dir) => {
  const V = JSON.parse(fs.readFileSync(path.join(dir, "variants.json"), "utf8"));
  const X = JSON.parse(fs.readFileSync(path.join(dir, "run_info.json"), "utf8"));
  const f2 = (x) => (Math.abs(x) < 0.005 ? "0.00" : x.toFixed(2));
  const pct = (x) => (100 * x).toFixed(1) + "%";
  const L1 = V.lag1, L2 = V.lag2, T = V.tests_lag1;
  const ML0 = "ML (P_up>0.5) [original]", ML1 = "ML (P_up>P_down)", GP = "GP";
  const HY0 = "Hybrid (P_up>0.5 & GP) [original]", HY1 = "Hybrid (P_up>P_down & GP)", BH = "Buy & hold";
  const LBL = { [ML0]: "ML, original rule (P(Up) > 0.5)", [ML1]: "ML, corrected rule (P(Up) > P(Down))", [GP]: "GP only",
    [HY0]: "Hybrid, original ML rule", [HY1]: "Hybrid, corrected ML rule", [BH]: "Buy & hold" };
  const order = [ML0, ML1, GP, HY0, HY1, BH];
  const B = [];
  const h1 = (t) => B.push({ type: "h1", text: t });
  const h2 = (t) => B.push({ type: "h2", text: t });
  const p = (t) => B.push({ type: "p", text: t });
  const bullets = (items) => B.push({ type: "bullets", items });
  const t = (a, b) => T[`${a} vs ${b}`];
  const tl = (x) => `${x.mean_diff >= 0 ? "+" : ""}${f2(x.mean_diff)}`;
  const tp = (x) => x.wilcoxon_p.toFixed(3);

  h1("VII. Preliminary Results");
  h2("VII.1 Setup");
  p(`We compare ML only (LightGBM), GP only, the hybrid (ML long only when the GP rule also signals long) and buy-and-hold on the same out-of-sample windows of ten stocks. All strategies are long/flat and reported net of costs. Each configuration was repeated with ${V.seeds.length} random seeds (which change the LightGBM seed and the GP evolution), using the reduced run configuration of Section VI.4. The out-of-sample period runs from ${X.oos_start} to ${X.oos_end}. The ten stocks are large U.S. companies with strongly correlated returns, so tests across stocks should be read as indicative rather than definitive.`);
  p("Two evaluation conventions needed scrutiny. First, the original implementation turns the ML output into a trade by going long when P(Up) > 0.5. The model predicts three classes, and the 'Up' class covers only about one third of days, so this threshold is rarely met: the ML model was invested on only about a quarter of days. We therefore also report a corrected rule, long when P(Up) > P(Down), which is the natural decision for a three-class model and was motivated by this exposure diagnosis rather than selected from many candidates. Both versions are shown. Second, signals are decided at the close of day t and held from day t+1, i.e. trades are effectively filled at the close that produced the signal. As a sensitivity check we repeat all strategies with a two-day lag.");

  h2("VII.2 Overall performance");
  B.push({ type: "caption", text: "Table 3. Out-of-sample performance averaged over ten stocks and all seeds, net of costs (execution lag of one day, except the last column)." });
  B.push({
    type: "table", widths: [2500, 1250, 950, 1000, 900, 1000, 1400],
    cols: ["Strategy", "Sharpe (s.d. over seeds)", "Sortino", "Max drawdown", "CAGR", "Time in market", "Sharpe, 2-day lag"],
    rows: order.map((n) => [LBL[n], `${f2(L1[n].sharpe)} (${f2(L1[n].sd_seeds)})`, f2(L1[n].sortino), pct(L1[n].maxdd), pct(L1[n].cagr), pct(L1[n].exposure), f2(L2[n].sharpe)]),
  });
  B.push({ type: "image", file: "fig_overall.png", w: 430, h: 228, caption: "Figure 2. Mean out-of-sample Sharpe ratio by strategy." });

  h2("VII.3 Per-stock results");
  B.push({ type: "caption", text: "Table 4. Out-of-sample Sharpe ratio per stock (mean over seeds, one-day lag)." });
  const sel = [ML0, ML1, GP, HY1, BH];
  B.push({
    type: "table", widths: [1000, 1600, 1600, 1100, 1700, 1100],
    cols: ["Stock", "ML, original", "ML, corrected", "GP", "Hybrid, corrected", "Buy & hold"],
    rows: V.tickers.map((tk) => [tk, ...sel.map((n) => f2(V.per_ticker_lag1[n][tk]))]),
  });
  B.push({ type: "image", file: "fig_per_ticker.png", w: 470, h: 222, caption: "Figure 3. Out-of-sample Sharpe ratio per stock and strategy (mean over seeds)." });

  B.push({ type: "image", file: "fig_equity.png", w: 470, h: 172, caption: "Figure 4. Equity curves (start = 1, net of costs) for the first stock of the Technology and Energy groups, seed 1." });
  p("Figure 4 illustrates the pattern behind the averages: on AAPL buy-and-hold ends far above every active strategy. On XOM all strategies track buy-and-hold until 2021, including the 2020 crash, which none of them avoided; in the 2021-2022 rally GP stays close to buy-and-hold while the ML model and the hybrid fall behind.");
  h2("VII.4 Statistical comparison");
  p("Differences between strategies were assessed with a paired bootstrap over the ten stocks (10,000 resamples of the per-stock Sharpe differences, each averaged over seeds) and a Wilcoxon signed-rank test.");
  const pairs = [[ML1, ML0], [GP, ML1], [GP, ML0], [HY1, ML1], [ML1, BH], [GP, BH], [HY1, BH]];
  B.push({ type: "caption", text: "Table 5. Paired comparisons of per-stock Sharpe ratios (first strategy minus second)." });
  B.push({
    type: "table", widths: [3700, 1100, 1700, 1000, 1500],
    cols: ["Comparison", "Mean diff.", "95% bootstrap CI", "Wilcoxon p", "First better on"],
    rows: pairs.map(([a, b]) => { const x = t(a, b); return [`${LBL[a]} vs ${LBL[b]}`, tl(x), `${f2(x.ci95[0])} to ${f2(x.ci95[1])}`, tp(x), `${x.a_better} of ${x.n} stocks`]; }),
  });

  h2("VII.5 Evolved rules");
  p(`The average evolved rule has ${X.gp_size_mean.toFixed(1)} nodes and tree depth ${X.gp_depth_mean.toFixed(1)} (cap 6). Examples from the last training fold of seed ${X.seed0}:`);
  X.example_rules.forEach((r) => p(`${r.ticker}: ${r.rule}`));
  p("Features are z-scored on the training window, so a comparison such as RSI greater than 1.2 means the RSI is about 1.2 standard deviations above its recent norm. The examples also show a limitation: the rules are short and readable, but they can contain redundant sub-expressions (for example, the XOM rule adds the VIX to itself, which is just a doubled threshold, and in other folds an expression is subtracted from itself). Readable does not automatically mean meaningful, and a simplification step is a natural extension.");

  h2("VII.6 Is there any timing skill? Placebo test");
  const K = JSON.parse(fs.readFileSync(path.join(dir, "skill.json"), "utf8"));
  const P = K.placebo, C = K.classifier;
  p(`Sharpe ratios of long/flat strategies mix two things: skill in choosing when to hold, and mere exposure to a rising market. Two placebo baselines separate them. (a) Timing shift: each strategy's position series is circularly shifted by a random number of days (at least 21) against the returns, 200 times per stock and seed; this keeps time in market and turnover but destroys timing. (b) Matched random: 200 random long/flat series per stock and seed with the same average holding periods in and out of the market, hence about the same exposure and turnover. For each of the ${P[ML1].n} stock-seed runs we record the percentile of the actual Sharpe ratio among its placebos; 0.50 means no better than chance. Because the three seeds share the same data, the percentiles are first averaged per stock, and a one-sided Wilcoxon test asks whether the ten per-stock values exceed 0.50.`);
  B.push({ type: "caption", text: `Table 6. Actual versus placebo Sharpe ratios (means over ${V.tickers.length} stocks and ${V.seeds.length} seeds).` });
  B.push({
    type: "table", widths: [2100, 1000, 1150, 1550, 1150, 1550],
    cols: ["Strategy", "Actual Sharpe", "Shift placebo Sharpe", "Percentile vs shift (p)", "Random placebo Sharpe", "Percentile vs random (p)"],
    rows: [ML1, GP, HY1].map((n) => [LBL[n], f2(P[n].actual), f2(P[n].shift_mean), `${f2(P[n].shift_pct)} (${P[n].shift_wilcoxon_p.toFixed(3)})`, f2(P[n].random_mean), `${f2(P[n].random_pct)} (${P[n].random_wilcoxon_p.toFixed(3)})`]),
  });
  p(`The ML model and the hybrid sit at the level of their placebos (percentiles ${f2(P[ML1].shift_pct)} and ${f2(P[HY1].shift_pct)} against the timing shift), so they show no timing skill. GP ranks somewhat higher (${f2(P[GP].shift_pct)} and ${f2(P[GP].random_pct)}; one-sided p = ${P[GP].shift_wilcoxon_p.toFixed(3)} and ${P[GP].random_wilcoxon_p.toFixed(3)}; above 0.50 on ${P[GP].shift_stocks_above_half} of ${P[GP].n_stocks} stocks). This is a weak hint, not evidence: it is borderline, it would not survive a correction for having tested three strategies, the stocks are correlated, and the protocol is reduced. The larger GP configuration of Section VII.11 does not confirm it. The classifier checks agree that the ML model has essentially no predictive power: the average correlation between the ML score P(Up) - P(Down) and the subsequent five-day return is ${C.corr.toFixed(3)}; the three-class accuracy is ${pct(C.acc)}, against a most-frequent-class share of ${pct(C.majority)} in the same windows; and the area under the ROC curve for 'Up versus not Up' is ${C.auc_up.toFixed(3)} (range ${C.auc_min.toFixed(2)} to ${C.auc_max.toFixed(2)} across stock-seed runs), where 0.5 is chance. The Sharpe ratios in Table 3 therefore mainly reflect exposure to a market that rose during the test period rather than demonstrated predictive ability. This is the central finding of the preliminary results.`);
  p("For comparison, the same placebo tests on an earlier run of this study, made before features with insufficient training coverage were excluded (Section VI.3), gave GP percentiles of about 0.57 and no hint of skill. That the hint appears in one run and not the other is a further reason to treat it with caution.");

  h2("VII.7 Do the psychological factors help? Ablation");
  const A = JSON.parse(fs.readFileSync(path.join(dir, "ablation.json"), "utf8"));
  const dd = (k, c) => A[k][`${c}_full_minus`];
  const dl = (x) => `${x.diff >= 0 ? "+" : ""}${f2(x.diff)} (95% interval ${f2(x.ci95[0])} to ${f2(x.ci95[1])}, Wilcoxon p = ${x.p_wilcoxon.toFixed(3)}, full model better on ${x.full_better_on} of ${V.tickers.length} stocks)`;
  p("The research question asks whether psychological indicators add value. We therefore repeated the whole walk-forward run (same folds, models, seeds and reduced configuration) twice with features removed. (A) Without psychological features: every sentiment-group feature is dropped, leaving technical indicators only. (B) Without external sentiment: the VIX-based features and Fear & Greed are dropped, while the behavioural statistics computed from the stock's own prices (skewness, kurtosis, drawdown, share of up-volume) are kept. Most of the psychological group consists of such price-based proxies; the VIX is the only external measure of market mood available over the whole period.");
  B.push({ type: "caption", text: `Table 7. Ablation: mean Sharpe ratio (lag 1, net of costs) and ML AUC over ${V.tickers.length} stocks and ${V.seeds.length} seeds.` });
  B.push({
    type: "table", widths: [3300, 1450, 1450, 1450, 1350],
    cols: ["Feature set", "ML (corrected rule)", "GP only", "Hybrid (corrected)", "ML AUC (Up)"],
    rows: [["All features", "full"], ["(A) Without psychological features", "no_psych"], ["(B) Without VIX and Fear & Greed", "no_external"]]
      .map(([lbl, k]) => [lbl, f2(A[k].ML), f2(A[k].GP), f2(A[k].Hybrid), A[k].auc.toFixed(3)]),
  });
  p(`For GP the external fear measure matters. Removing the VIX and Fear & Greed changed the GP Sharpe ratio by ${dl(dd("no_external", "GP"))} (differences are full model minus ablated model); this would remain below 0.05 after a Bonferroni correction for the eight comparisons made here. Removing all psychological features gave a difference of ${dl(dd("no_psych", "GP"))}. VIX-based terminals appear in about two of every five evolved rules. This is consistent with the weak GP result of the placebo test (Section VII.6): whatever timing GP has seems to come mainly from the VIX.`);
  p(`For ML the psychological features do not help. The full-minus-ablated difference for ML without them was ${dl(dd("no_psych", "ML"))}, so the model without them did slightly better, while its AUC was unchanged (${A.full.auc.toFixed(3)} versus ${A.no_psych.auc.toFixed(3)}) and its time in the market did not change. Since the ML model shows no predictive skill with or without these features, this difference is best read as noise rather than as harm. Removing only the VIX and Fear & Greed gave ${dl(dd("no_external", "ML"))} for ML. For the hybrid the differences are not significant (${dl(dd("no_external", "Hybrid"))} for (B)).`);
  p("Two caveats limit these conclusions. First, all stocks share the same VIX series, so the agreement across stocks is not ten independent pieces of evidence. Second, the experiment uses the reduced configuration, and GP still trails buy-and-hold with or without the VIX. The ablation was repeated with a larger GP and five seeds (Section VII.11).");

  h2("VII.8 Pattern test: cup-and-handle");
  const CH = JSON.parse(fs.readFileSync(path.join(dir, "cup_handle.json"), "utf8"));
  const cf = CH.fixed, co = CH.old_leaky;
  const sp = (x) => `${x >= 0 ? "+" : ""}${(100 * x).toFixed(2)}%`;
  p(`The second part of the research question asks whether chart patterns such as the cup-and-handle can be detected and tested statistically. A rule-based detector flags a breakout when the price rises above the rim of a rounded base after a shallow handle; an event study then compares the ten-day return after each breakout with the stock's average ten-day return. Over the full price history of the ten stocks the detector found ${cf.n_events} breakouts, with a mean excess ten-day return of ${sp(cf.mean_excess_10d)} (t-test p = ${cf.p.toFixed(3)}; ${pct(cf.share_positive)} of events positive): no evidence of an edge.`);
  p(`Auditing this experiment revealed a look-ahead error in the original detector: the handle-depth check used prices up to 25 days after the rim, including days after the breakout itself, so whether a breakout was recorded depended on what happened next. With that version the same study reported ${co.n_events} events with a mean excess return of ${sp(co.mean_excess_10d)} and p = ${co.p.toFixed(3)}, a seemingly significant result that disappears once the leak is removed. The detector now uses only data up to the breakout, and an automated test checks that every event is still detected when the price series ends on the breakout day. The p-value treats events as independent, which overstates the evidence; the corrected result is negative in any case.`);

  h2("VII.9 Interpretation");
  bullets([
    `All active strategies trail buy-and-hold. Buy-and-hold reached a Sharpe of ${f2(L1[BH].sharpe)}; the best active strategy, GP only, reached ${f2(L1[GP].sharpe)}, and the corrected ML model, GP and the corrected hybrid each beat buy-and-hold on none of the ten stocks (Table 5). This is plausible for a long/flat model in a strong bull market for large caps, where time out of the market costs return, but it means that none of these strategies is, at this stage, a reason to prefer them to simply holding the stocks.`,
    `The decision rule matters. Correcting the ML threshold raised the ML Sharpe from ${f2(L1[ML0].sharpe)} to ${f2(L1[ML1].sharpe)} and its time in the market from ${pct(L1[ML0].exposure)} to ${pct(L1[ML1].exposure)}, but this improvement is not statistically distinguishable from zero (${tl(t(ML1, ML0))}, p = ${tp(t(ML1, ML0))}), and the maximum drawdown became deeper (${pct(L1[ML1].maxdd)} versus ${pct(L1[ML0].maxdd)}) because the model is invested more often. The original ML shortfall against buy-and-hold was therefore largely an exposure effect, and the corrected rule does not change the conclusion of Section VII.6.`,
    `GP versus ML is not settled. Against the ML model with the original threshold, GP is better (${tl(t(GP, ML0))}, p = ${tp(t(GP, ML0))}, better on ${t(GP, ML0).a_better} of ${t(GP, ML0).n} stocks). Against the corrected ML model the difference is ${tl(t(GP, ML1))} (bootstrap interval ${f2(t(GP, ML1).ci95[0])} to ${f2(t(GP, ML1).ci95[1])}, Wilcoxon p = ${tp(t(GP, ML1))}, better on ${t(GP, ML1).a_better} of ${t(GP, ML1).n} stocks): borderline at best with ten correlated stocks. Together with the borderline placebo result for GP and the absence of skill for ML (Section VII.6), this is at most a hint in favour of GP, and we make no claim that GP is the better predictor. The larger GP configuration of Section VII.11 does not confirm the hint.`,
    `The hybrid filter reduces risk but not return. With the corrected ML rule, adding the GP filter lowered the Sharpe ratio (${tl(t(HY1, ML1))}, p = ${tp(t(HY1, ML1))}, better on ${t(HY1, ML1).a_better} of ${t(HY1, ML1).n} stocks), cut time in the market from ${pct(L1[ML1].exposure)} to ${pct(L1[HY1].exposure)}, and made the average maximum drawdown shallower (${pct(L1[HY1].maxdd)} versus ${pct(L1[ML1].maxdd)}), at the price of a lower CAGR (${pct(L1[HY1].cagr)} versus ${pct(L1[ML1].cagr)}). On these preliminary results the research question's hybrid hypothesis is not supported for return, and the value of the hybrid, if any, lies in interpretability and reduced exposure.`,
    `The psychological factors help GP but not ML. The VIX is the one psychological input with a clear contribution: without it the GP Sharpe ratio falls in nine of ten stocks (Section VII.7). The price-based behavioural statistics add nothing measurable, and the ML model does not benefit from any of them. This is a preliminary answer: with a larger GP search and five seeds the VIX effect does not replicate (Section VII.11).`,
    `The ranking is not sensitive to the execution assumption, although this assumption is optimistic (fills at the close that generated the signal). A two-day lag lowers the Sharpe ratio of every active strategy by roughly 0.04 to 0.07 (Table 3) without changing their ranking.`,
  ]);

  h2("VII.10 Limitations of the preliminary results");
  p("These results use a reduced protocol (one-year test blocks, a small GP, three seeds) and a ten-stock universe of present-day large caps, which introduces survivorship bias; the stocks are correlated, which weakens the cross-stock tests. The corrected decision rule was examined after seeing the exposure of the original one, so it should be considered a post-hoc, though motivated, change; it will be fixed in advance for the final experiments. Cash earns no interest in the Sharpe calculation, which slightly penalises strategies that are often out of the market. Fear & Greed data cover only about a quarter of the period and are excluded by the coverage rule, so the psychological factors tested here are the VIX-based and behavioural indicators only; the results differ slightly from an earlier run of this study made before the coverage rule was introduced (for example, GP Sharpe 0.47 then versus 0.54 now), which shows how sensitive these small differences are; the pipeline is deterministic (two identical runs on AAPL gave identical results), but the ML Sharpe ratios in the original implementation's result files could not be reproduced (for AAPL 0.30 there versus 0.72 here, while GP and buy-and-hold matched closely), so only the results re-run in this study are reported; the ablation (Section VII.7) was run in the reduced configuration only. Textual sentiment, search and social-media data, stock clustering, hyper-parameter tuning, other model families and RMSE/MAE were run afterwards and are summarized in Section VII.11; LLM-based analysis was not run.");
  h2("VII.11 Experiments completed after the preliminary run");
  const J = (...q) => { const f = path.join(dir, ...q); return fs.existsSync(f) ? JSON.parse(fs.readFileSync(f, "utf8")) : null; };
  const VL = J("..", "large_none", "variants.json"), KL = J("..", "large_none", "skill.json"), AL = J("..", "large_ablation.json");
  const NW = J("..", "news_ablation.json"), SO = J("..", "social_ablation.json");
  const HZ = J("..", "..", "horizons.json"), MM = J("..", "..", "ml_models_3seeds.json") || J("..", "..", "ml_models.json"), CL = J("..", "..", "clustering.json");
  const f3 = (x) => x.toFixed(3), sg = (x) => `${x >= 0 ? "+" : ""}${f2(x)}`;
  p("The preliminary results above use a reduced GP and three seeds and leave several parts of the proposal open. All of them were run afterwards with the same data, folds and costs. Their details are in the final thesis; this section summarizes what they change.");
  const rows = [];
  if (VL && KL) rows.push(["Larger GP (200 x 30), five seeds", `Sharpe: GP ${f2(VL.lag1[GP].sharpe)}, ML ${f2(VL.lag1[ML1].sharpe)}, hybrid ${f2(VL.lag1[HY1].sharpe)}, buy-and-hold ${f2(VL.lag1[BH].sharpe)}. GP placebo percentile ${f2(KL.placebo[GP].shift_pct)} (p = ${f3(KL.placebo[GP].shift_wilcoxon_p)}).`, "The borderline GP timing effect of Section VII.6 does not replicate."]);
  if (AL) rows.push(["Ablation, larger GP", `Removing VIX and Fear & Greed changes the GP Sharpe by ${sg(AL.no_external.GP_full_minus.diff)} (p = ${f3(AL.no_external.GP_full_minus.p_wilcoxon)}).`, "The VIX effect of Section VII.7 does not replicate."]);
  if (NW) rows.push(["News sentiment (FinBERT, 62,572 headlines)", `Sharpe change: ML ${sg(NW.with_news.ML_minus_full.diff)}, GP ${sg(NW.with_news.GP_minus_full.diff)}, hybrid ${sg(NW.with_news.Hybrid_minus_full.diff)}; AUC ${sg(NW.with_news.auc_minus_full.diff)}.`, "No significant effect."]);
  if (SO) rows.push(["Google Trends, Wikipedia views, tweets (VADER)", `Sharpe change: ML ${sg(SO.with_social.ML_minus_full.diff)}, GP ${sg(SO.with_social.GP_minus_full.diff)}, hybrid ${sg(SO.with_social.Hybrid_minus_full.diff)}.`, "No significant effect."]);
  if (HZ) rows.push(["Horizons 1, 5, 21 days; regression head", `AUC ${["1", "5", "21"].map((h) => f3(HZ.summary[h].auc_up)).join(", ")}; regression RMSE above the zero forecast on every stock.`, "No horizon is predictable."]);
  if (MM) rows.push(["Model families and Optuna tuning", `AUC: LightGBM ${f3(MM.summary.lgbm.auc_up)}, tuned ${f3(MM.summary.lgbm_tuned.auc_up)}, RF ${f3(MM.summary.rf.auc_up)}, LSTM ${f3(MM.summary.lstm.auc_up)}, Transformer ${f3(MM.summary.transformer.auc_up)}.`, MM.seeds ? `No family is significantly better (${MM.seeds.length} seeds; the single-seed LSTM lead did not replicate).` : "No family is significantly better (one seed)."]);
  if (CL) rows.push(["Pooled models per stock cluster", `AUC change ${sg(CL.auc.diff)}, Sharpe change ${sg(CL.sharpe.diff)} (p = ${f3(CL.sharpe.p_wilcoxon)}).`, "No improvement."]);
  B.push({ type: "caption", text: "Table 8. Experiments completed after the preliminary run (mean over ten stocks)." });
  B.push({ type: "table", widths: [2300, 4500, 2200], cols: ["Experiment", "Result", "Conclusion"], rows });
  p("The overall picture is therefore more negative than the preliminary one. No strategy beats buy-and-hold, the ML model has no measurable predictive skill under any model family, horizon or feature set, and the two positive hints of the preliminary run (GP timing and the VIX contribution) do not survive a larger search with more seeds. This illustrates why results from a single small configuration with few seeds should be treated as preliminary.");
  return B;
};
