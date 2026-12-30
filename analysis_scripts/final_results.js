// Final thesis: Chapter 7 (experiments) generated from the result files.
// dir layout (results/raw_runs): results3/{variants,aux,skill,ablation,extra,cup_handle}.json,
// large_none/{variants,skill,extra}.json, large_ablation.json, ../horizons.json, ../clustering.json
const fs = require("fs");
const path = require("path");

exports.build = (dir) => {
  const J = (...p) => { const f = path.join(dir, ...p); return fs.existsSync(f) ? JSON.parse(fs.readFileSync(f, "utf8")) : null; };
  const R3 = (n) => J("results3", n);
  const V = R3("variants.json"), X = R3("run_info.json"), K = R3("skill.json"), A = R3("ablation.json"), E = R3("extra.json"), CH = R3("cup_handle.json");
  const VL = J("large_none", "variants.json"), KL = J("large_none", "skill.json"), EL = J("large_none", "extra.json"), AL = J("large_ablation.json");
  const HZ = J("..", "horizons.json"), CL = J("..", "clustering.json");
  const f2 = (x) => (x === null || x === undefined ? "n/a" : Math.abs(x) < 0.005 ? "0.00" : x.toFixed(2));
  const f3 = (x) => x.toFixed(3);
  const pct = (x) => (100 * x).toFixed(1) + "%";
  const sgn = (x) => `${x >= 0 ? "+" : ""}${f2(x)}`;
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
  const caption = (t) => B.push({ type: "caption", text: t });
  const table = (cols, widths, rows) => B.push({ type: "table", cols, widths, rows });
  const tt = (Vv, a, b) => Vv.tests_lag1[`${a} vs ${b}`];
  const tl = (x) => sgn(x.mean_diff);
  const tp = (x) => f3(x.wilcoxon_p);
  const L1 = V.lag1, L2 = V.lag2;

  h1("6. Experiments");
  h2("6.1 Setup");
  p(`All experiments use the ten stocks and the walk-forward protocol of Section 5.6 with 252-day test blocks. The out-of-sample period runs from ${X.oos_start} to ${X.oos_end}. All strategies are long/flat and reported net of costs. The main experiments (Sections 7.1-7.5) use ${V.seeds.length} seeds and the reduced GP setting (population 60, 15 generations).${VL ? ` Section 7.2 repeats them with a larger GP (population 200, 30 generations) and ${VL.seeds.length} seeds.` : ""} The stocks are strongly correlated, so tests across stocks are indicative rather than exact.`);

  h2("6.2 List of experiments");
  p("Each experiment answers one of the research questions of Section 1.2. All of them use the same data, folds and costs; settings were fixed before the test periods were evaluated, except the ML decision rule (Section 5.3).");
  table(["Experiment", "What is varied", "Question", "Results"], [2600, 3300, 900, 1200], [
    ["E1 Main comparison", "ML, GP, hybrid, buy-and-hold; two ML decision rules; one- and two-day execution lag", "RQ1", "Section 7.1"],
    ["E2 Statistical tests and GP search effort", "Paired tests over stocks; reduced (60 x 15) vs larger (200 x 30) GP", "RQ1", "Section 7.2"],
    ["E3 Placebo tests", "Circular timing shifts and exposure-matched random strategies", "RQ2", "Section 7.3"],
    ["E4 Ablation", "Without psychological features; without VIX and Fear & Greed", "RQ3", "Section 7.4"],
    ["E5 Regimes, fear, complexity", "Bull/bear/sideways; high-VIX vs calm days; information ratio, complexity-adjusted return", "RQ4", "Section 7.5"],
    ["E6 Horizons and regression", "1-, 5- and 21-day labels; regression head with RMSE/MAE", "RQ4", "Section 7.6"],
    ["E7 Stock clustering", "Pooled models per cluster of similar stocks", "RQ4", "Section 7.7"],
    ["E8 Cup-and-handle", "Event study, original vs corrected detector", "RQ5", "Section 7.8"],
    ["E9 Interpretability", "Size and content of evolved rules", "RQ1", "Section 7.9"],
    ["E10 Combinations and portfolio", "Union and soft-vote ensembles; equal-weight and inverse-volatility portfolios", "RQ1, RQ2", "Section 7.10"],
    ["E11 News sentiment", "FinBERT headline features added to ML and GP", "RQ3", "Section 7.11"],
    ["E12 Model families and tuning", "Tuned LightGBM, Random Forest, LSTM, Transformer", "RQ2", "Section 7.12"],
    ["E13 Attention and social media", "Google Trends, Wikipedia page views, Twitter sentiment (VADER) added", "RQ3", "Section 7.13"],
  ]);

  h1("7. Results");
  // ---- 5.2 main comparison
  h2("7.1 Main comparison");
  caption("Table 7.1. Out-of-sample performance, mean over ten stocks and all seeds, net of costs (one-day execution lag, except the last column).");
  table(["Strategy", "Sharpe (s.d. over seeds)", "Sortino", "Max drawdown", "CAGR", "Time in market", "Sharpe, 2-day lag"], [2500, 1250, 950, 1000, 900, 1000, 1400],
    order.map((n) => [LBL[n], `${f2(L1[n].sharpe)} (${f2(L1[n].sd_seeds)})`, f2(L1[n].sortino), pct(L1[n].maxdd), pct(L1[n].cagr), pct(L1[n].exposure), f2(L2[n].sharpe)]));
  B.push({ type: "image", file: "results3/fig_overall.png", w: 430, h: 228, caption: "Figure 7.1. Mean out-of-sample Sharpe ratio by strategy." });
  p(`Buy-and-hold has the highest Sharpe ratio (${f2(L1[BH].sharpe)}). Among the active strategies GP only is best (${f2(L1[GP].sharpe)}), followed by the corrected ML model (${f2(L1[ML1].sharpe)}) and the corrected hybrid (${f2(L1[HY1].sharpe)}). The original ML rule was in the market on only ${pct(L1[ML0].exposure)} of days. The corrected rule raises this to ${pct(L1[ML1].exposure)} and the Sharpe ratio to ${f2(L1[ML1].sharpe)}. A two-day execution lag lowers every active Sharpe ratio but does not change the ranking.`);
  caption("Table 7.2. Out-of-sample Sharpe ratio per stock (mean over seeds, one-day lag).");
  const sel = [ML0, ML1, GP, HY1, BH];
  table(["Stock", "ML, original", "ML, corrected", "GP", "Hybrid, corrected", "Buy & hold"], [1000, 1600, 1600, 1100, 1700, 1100],
    V.tickers.map((tk) => [tk, ...sel.map((n) => f2(V.per_ticker_lag1[n][tk]))]));
  B.push({ type: "image", file: "results3/fig_per_ticker.png", w: 470, h: 222, caption: "Figure 7.2. Out-of-sample Sharpe ratio per stock and strategy (mean over seeds)." });
  B.push({ type: "image", file: "results3/fig_equity.png", w: 470, h: 172, caption: "Figure 7.3. Equity curves (start = 1, net of costs) for AAPL and XOM, seed 1." });
  p("Figure 7.3 illustrates the pattern behind the averages. On AAPL, buy-and-hold ends far above every active strategy. On XOM, all strategies track buy-and-hold until 2021, including the 2020 crash, which none of them avoided. In the 2021-2022 rally GP stays close to buy-and-hold, while the ML model and the hybrid fall behind.");

  h2("7.2 Statistical comparison and the larger GP configuration");
  p("Differences between strategies are tested per stock (mean over seeds) with a paired bootstrap (10,000 resamples) and a Wilcoxon signed-rank test over the ten stocks.");
  const pairs = [[ML1, ML0], [GP, ML1], [GP, ML0], [HY1, ML1], [ML1, BH], [GP, BH], [HY1, BH]];
  const cmpRows = (Vv) => pairs.map(([a, b]) => { const x = tt(Vv, a, b); return [`${LBL[a]} vs ${LBL[b]}`, tl(x), `${f2(x.ci95[0])} to ${f2(x.ci95[1])}`, tp(x), `${x.a_better} of ${x.n}`]; });
  caption(`Table 7.3. Paired comparisons of per-stock Sharpe ratios, reduced GP setting, ${V.seeds.length} seeds (first strategy minus second).`);
  table(["Comparison", "Mean diff.", "95% bootstrap CI", "Wilcoxon p", "First better on (stocks)"], [3700, 1100, 1700, 1000, 1500], cmpRows(V));
  p(`With the reduced setting, GP beats the original ML rule (${tl(tt(V, GP, ML0))}, p = ${tp(tt(V, GP, ML0))}). Its advantage over the corrected ML rule is borderline (${tl(tt(V, GP, ML1))}, p = ${tp(tt(V, GP, ML1))}). The hybrid filter lowers the Sharpe ratio relative to ML alone (${tl(tt(V, HY1, ML1))}, p = ${tp(tt(V, HY1, ML1))}). Every active strategy is below buy-and-hold on every stock.`);
  if (VL) {
    const sb = [ML1, GP, HY1, BH];
    caption(`Table 7.4. Reduced versus larger GP setting: mean Sharpe ratio (one-day lag) and time in market.`);
    table(["Strategy", `Reduced (60 x 15), ${V.seeds.length} seeds`, `Larger (200 x 30), ${VL.seeds.length} seeds`, "Time in market (larger)"], [3000, 2000, 2000, 2000],
      sb.map((n) => [LBL[n], f2(L1[n].sharpe), `${f2(VL.lag1[n].sharpe)} (s.d. ${f2(VL.lag1[n].sd_seeds)})`, pct(VL.lag1[n].exposure)]));
    caption(`Table 7.5. Paired comparisons, larger GP setting, ${VL.seeds.length} seeds.`);
    table(["Comparison", "Mean diff.", "95% bootstrap CI", "Wilcoxon p", "First better on (stocks)"], [3700, 1100, 1700, 1000, 1500], cmpRows(VL));
    const d = VL.lag1[GP].sharpe - L1[GP].sharpe;
    p(`More GP search changed the GP Sharpe ratio by ${sgn(d)} (from ${f2(L1[GP].sharpe)} to ${f2(VL.lag1[GP].sharpe)}). In the larger setting, the GP versus corrected ML comparison gives ${tl(tt(VL, GP, ML1))} (p = ${tp(tt(VL, GP, ML1))}, GP better on ${tt(VL, GP, ML1).a_better} of ${tt(VL, GP, ML1).n} stocks), and the hybrid versus ML gives ${tl(tt(VL, HY1, ML1))} (p = ${tp(tt(VL, HY1, ML1))}). The ML model itself does not depend on the GP setting, so its differences between the two runs come only from the different seeds.`);
  }

  // ---- 5.4 placebo
  h2("7.3 Timing skill: placebo tests");
  const plRows = (Kk) => [ML1, GP, HY1].map((n) => { const P = Kk.placebo[n]; return [LBL[n], f2(P.actual), f2(P.shift_mean), `${f2(P.shift_pct)} (${f3(P.shift_wilcoxon_p)})`, f2(P.random_mean), `${f2(P.random_pct)} (${f3(P.random_wilcoxon_p)})`]; });
  caption(`Table 7.6. Actual versus placebo Sharpe ratios and percentiles (one-sided Wilcoxon p against 0.5 in brackets), reduced setting.`);
  table(["Strategy", "Actual Sharpe", "Shift placebo", "Percentile vs shift (p)", "Matched random", "Percentile vs random (p)"], [2100, 1000, 1150, 1550, 1150, 1550], plRows(K));
  B.push({ type: "image", file: "figs_final/fig_placebo.png", w: 520, h: 190, caption: "Figure 7.4. Left: actual Sharpe ratios against their placebos. Right: percentile of the actual Sharpe ratio among the placebos (0.5 = no timing skill)." });
  const P = K.placebo, C = K.classifier;
  p(`The ML model and the hybrid perform at the level of their placebos (percentiles ${f2(P[ML1].shift_pct)} and ${f2(P[HY1].shift_pct)} against the timing shift), so they show no timing skill. GP ranks somewhat higher (${f2(P[GP].shift_pct)} and ${f2(P[GP].random_pct)}; one-sided p = ${f3(P[GP].shift_wilcoxon_p)} and ${f3(P[GP].random_wilcoxon_p)}; above 0.5 on ${P[GP].shift_stocks_above_half} of ${P[GP].n_stocks} stocks). This is borderline and would not survive a correction for testing three strategies.`);
  if (KL) {
    caption(`Table 7.7. Placebo tests, larger GP setting (${VL.seeds.length} seeds).`);
    table(["Strategy", "Actual Sharpe", "Shift placebo", "Percentile vs shift (p)", "Matched random", "Percentile vs random (p)"], [2100, 1000, 1150, 1550, 1150, 1550], plRows(KL));
    const PL = KL.placebo;
    p(`With the larger GP, the GP percentiles are ${f2(PL[GP].shift_pct)} (shift, p = ${f3(PL[GP].shift_wilcoxon_p)}) and ${f2(PL[GP].random_pct)} (matched random, p = ${f3(PL[GP].random_wilcoxon_p)}), and the ML model stays at ${f2(PL[ML1].shift_pct)}.`);
  }
  p(`The classifier checks agree that the ML model has essentially no predictive power. The correlation between the score P(Up) − P(Down) and the next five-day return is ${f3(C.corr)}. The three-class accuracy is ${pct(C.acc)}, below the majority-class share of ${pct(C.majority)}. The AUC for Up versus not-Up is ${f3(C.auc_up)} (range ${f2(C.auc_min)} to ${f2(C.auc_max)} across runs), where 0.5 is chance. The Sharpe ratios of the ML strategies therefore reflect exposure to a market that rose during the test period, not predictive ability.`);

  // ---- 5.5 ablation
  h2("7.4 Do the psychological factors help? Ablation");
  const dl = (x) => `${sgn(x.diff)} (95% interval ${f2(x.ci95[0])} to ${f2(x.ci95[1])}, Wilcoxon p = ${f3(x.p_wilcoxon)}, full model better on ${x.full_better_on} of 10 stocks)`;
  p("The run is repeated twice with features removed, keeping the same folds, models and seeds. (A) Without psychological features: all features of the psychological group are dropped, leaving technical indicators only. (B) Without external sentiment: the VIX features and Fear & Greed are dropped, but the behavioural statistics computed from each stock's own prices are kept. Most of the psychological group consists of these price-based proxies. The VIX is the only external measure of market mood available over the whole period.");
  const abRows = (Aa) => [["All features", "full"], ["(A) Without psychological features", "no_psych"], ["(B) Without VIX and Fear & Greed", "no_external"]]
    .filter(([, k]) => Aa[k]).map(([lbl, k]) => [lbl, f2(Aa[k].ML), f2(Aa[k].GP), f2(Aa[k].Hybrid), f3(Aa[k].auc)]);
  caption(`Table 7.8. Ablation, reduced setting: mean Sharpe ratio and ML AUC (${V.seeds.length} seeds).`);
  table(["Feature set", "ML (corrected)", "GP only", "Hybrid (corrected)", "ML AUC (Up)"], [3300, 1450, 1450, 1450, 1350], abRows(A));
  B.push({ type: "image", file: "figs_final/fig_ablation.png", w: 430, h: 212, caption: "Figure 7.5. Mean Sharpe ratio with all features and without the VIX and Fear & Greed (larger GP setting, 5 seeds; the reduced setting is in Table 7.8)." });
  const dd = (Aa, k, c) => Aa[k][`${c}_full_minus`];
  p(`For GP the external fear measure matters. Removing the VIX and Fear & Greed gives a full-minus-ablated difference of ${dl(dd(A, "no_external", "GP"))}, which remains below 0.05 after a Bonferroni correction for the eight comparisons. Removing all psychological features gives ${dl(dd(A, "no_psych", "GP"))}. VIX terminals appear in about two of every five evolved rules.`);
  p(`For ML the psychological features do not help. The difference without them is ${dl(dd(A, "no_psych", "ML"))}, so the model without them did slightly better. Its AUC is unchanged (${f3(A.full.auc)} versus ${f3(A.no_psych.auc)}), and so is its time in the market. Since the ML model has no predictive skill either way, this difference is best read as noise.`);
  if (AL) {
    caption(`Table 7.9. Ablation (B) in the larger GP setting (${VL ? VL.seeds.length : ""} seeds).`);
    table(["Feature set", "ML (corrected)", "GP only", "Hybrid (corrected)", "ML AUC (Up)"], [3300, 1450, 1450, 1450, 1350], abRows(AL));
    p(`In the larger setting, removing the VIX and Fear & Greed gives a GP difference of ${dl(dd(AL, "no_external", "GP"))}, an ML difference of ${dl(dd(AL, "no_external", "ML"))} and a hybrid difference of ${dl(dd(AL, "no_external", "Hybrid"))}.`);
  }
  p("Caveat: all stocks share the same VIX series, so agreement across stocks is not ten independent pieces of evidence.");

  // ---- 5.6 regimes and fear
  h2("7.5 Market regimes, fear and complexity");
  const Ee = EL || E;
  const regStr = ["ML", "GP", "Hybrid", "Buy & hold"];
  p(`Regimes are labelled from SPY: bull when SPY is above its 200-day average and the average is rising, bear when it is below and falling, and sideways otherwise. In the out-of-sample period ${pct(Ee.ML.share_bull)} of days are bull, ${pct(Ee.ML.share_bear)} bear and ${pct(Ee.ML.share_sideways)} sideways. High-fear days are days with the VIX at or above its 80th percentile in the period. This is a descriptive split, not a trading rule.`);
  caption(`Table 7.10. Sharpe ratio by regime and by fear level, information ratio against buy-and-hold (${EL ? "larger" : "reduced"} GP setting).`);
  table(["Strategy", "Bull", "Bear", "Sideways", "High fear", "Calm", "Info. ratio vs B&H"], [1700, 1050, 1050, 1150, 1150, 1050, 1500],
    regStr.map((s) => [s, f2(Ee[s].sharpe_bull), f2(Ee[s].sharpe_bear), f2(Ee[s].sharpe_sideways), f2(Ee[s].sharpe_high_fear), f2(Ee[s].sharpe_calm), s === "Buy & hold" ? "-" : f2(Ee[s].info_ratio)]));
  p(`No active strategy protects against high-fear periods better than buy-and-hold. On high-fear days the Sharpe ratios are negative for all strategies (GP ${f2(Ee.GP.sharpe_high_fear)}, buy-and-hold ${f2(Ee["Buy & hold"].sharpe_high_fear)}). All information ratios against buy-and-hold are negative. The complexity-adjusted return of GP (information ratio divided by average tree depth ${f2(Ee.GP.gp_depth)}) is ${f2(Ee.GP.complexity_adj)}. It is negative because the information ratio is negative, so it does not reward GP's simplicity here.`);

  // ---- 5.7 horizons and regression
  if (HZ) {
    h2("7.6 Prediction horizons and regression error");
    const S = HZ.summary, hs = ["1", "5", "21"];
    p(`The ML model was retrained for horizons of 1, 5 and 21 trading days (seed ${HZ.seed}), both as the three-class classifier and as a regressor of the forward return. Positions are rebalanced daily. RMSE and MAE are compared with two naive forecasts: zero, and the mean return of the training window.`);
    caption("Table 7.11. ML by horizon: classifier and regressor, mean over ten stocks.");
    table(["Horizon (days)", "AUC (Up)", "Sharpe (classifier)", "Shift pct. (classifier)", "RMSE / RMSE zero", "MAE / MAE zero", "IC", "Sharpe (regressor)", "Buy & hold"], [900, 900, 1050, 1050, 1100, 1100, 800, 1050, 1000],
      hs.map((h) => { const s = S[h]; return [h, f3(s.auc_up), f2(s.sharpe_clf), f2(s.shift_pct_clf), f3(s.rmse / s.rmse_zero), f3(s.mae / s.mae_zero), f3(s.ic), f2(s.sharpe_reg), f2(s.sharpe_bh)]; }));
    const best = hs.reduce((a, h) => (S[h].auc_up > S[a].auc_up ? h : a), "1");
    p(`At every horizon the AUC is close to 0.5 (highest at ${best} ${Number(best) === 1 ? "day" : "days"}: ${f3(S[best].auc_up)}). The RMSE of the regression forecast is ${hs.map((h) => f3(S[h].rmse / S[h].rmse_zero)).join(", ")} times that of the zero forecast for 1, 5 and 21 days; it is below the zero forecast on ${hs.map((h) => S[h].stocks_rmse_below_zero_forecast).join(", ")} of 10 stocks respectively, and below the training-mean forecast on ${hs.map((h) => S[h].stocks_rmse_below_mean_forecast).join(", ")} of 10. The information coefficients are ${hs.map((h) => f3(S[h].ic)).join(", ")}. In short, the regression head does not forecast returns better than a naive constant at any horizon, which is consistent with the classifier results. The one-day classifier has the highest AUC and a placebo percentile of ${f2(S['1'].shift_pct_clf)}, but this is a single seed, its Sharpe ratio (${f2(S['1'].sharpe_clf)}) remains far below buy-and-hold (${f2(S['1'].sharpe_bh)}), and daily rebalancing at this horizon is the most sensitive to costs; we treat it as a direction for future work, not as a finding.`);
  }

  // ---- 5.8 clustering
  if (CL) {
    h2("7.7 Stock clustering");
    const cl = Object.values(CL.clusters).map((m) => m.join(", ")).join("; ");
    p(`Stocks were clustered using only the first three years (the first training window), by hierarchical clustering on the correlation of daily returns with k = ${CL.k}. The resulting clusters are: ${cl}. They only partly follow the sectors: the three technology stocks other than Apple form one cluster, Apple is on its own, and energy and healthcare are merged, which reflects the weak correlation of the defensive and energy stocks with technology in 2013-2015 rather than a common business driver. For each cluster, one pooled LightGBM classifier (5-day label, with a stock identifier as an extra feature) was trained on the rows of all its stocks, with date-based walk-forward folds. It was compared with per-stock models trained with the same seed.`);
    caption("Table 7.12. Pooled (cluster) versus per-stock ML models, mean over ten stocks.");
    table(["Metric", "Per-stock models", "Pooled by cluster", "Difference", "Wilcoxon p", "Pooled better on"], [1600, 1600, 1600, 1300, 1300, 1600],
      [["AUC (Up)", "auc"], ["Sharpe (corrected rule)", "sharpe"]].map(([l, k]) => [l, f3(CL[k].single), f3(CL[k].pooled), sgn(CL[k].diff), f3(CL[k].p_wilcoxon), `${CL[k].pooled_better_on} of 10`]));
    p(`Pooling similar stocks triples or quadruples the training data per model. It changed the AUC by ${sgn(CL.auc.diff)} and the Sharpe ratio by ${sgn(CL.sharpe.diff)} (p = ${f3(CL.sharpe.p_wilcoxon)}). Clustering therefore does not turn the weak ML signal into a useful one in this universe.`);
  }

  // ---- 5.9 cup and handle
  h2("7.8 Pattern test: cup-and-handle");
  const cf = CH.fixed, co = CH.old_leaky;
  const sp = (x) => `${x >= 0 ? "+" : ""}${(100 * x).toFixed(2)}%`;
  p(`A rule-based detector flags a breakout when the price rises above the rim of a rounded base after a shallow handle. An event study then compares the ten-day return after each breakout with the stock's average ten-day return. Over the full history of the ten stocks the detector found ${cf.n_events} breakouts, with a mean excess ten-day return of ${sp(cf.mean_excess_10d)} (t-test p = ${f3(cf.p)}; ${pct(cf.share_positive)} of events positive). This is no evidence of an edge.`);
  p(`Auditing this experiment revealed a look-ahead error in the original detector. Its handle-depth check used prices up to 25 days after the rim, including days after the breakout itself. With that version the same study reported ${co.n_events} events with a mean excess return of ${sp(co.mean_excess_10d)} and p = ${f3(co.p)}: a seemingly significant result that disappears once the leak is removed. The detector now uses only data up to the breakout, and an automated test checks that every event is still detected when the series ends on the breakout day. The t-test treats events as independent, which overstates the evidence, but the corrected result is negative in any case.`);

  // ---- 5.10 rules
  h2("7.9 Evolved rules and interpretability");
  p(`The average evolved rule has ${X.gp_size_mean.toFixed(1)} nodes and depth ${X.gp_depth_mean.toFixed(1)} (cap 6). Examples from the last training fold of seed ${X.seed0}:`);
  X.example_rules.forEach((r) => p(`${r.ticker}: ${r.rule}`));
  p("Features are z-scored on the training window, so 'adx_14 < sent_vix + sent_vix' means: hold XOM while the trend-strength index, in standard-deviation units, is below twice the standardized VIX. Rules of this size can be read and checked by a person, which is the main practical advantage of GP over the ML model. The examples also show a weakness: rules can contain redundant parts (adding a term to itself, or subtracting a term from itself), so readable does not automatically mean meaningful. A simplification step after evolution would address this.");


  // ---- 5.11 combinations and portfolio
  const PF = J("results3", "portfolio.json"), SC = J("results3", "skill_combos.json");
  if (PF) {
    h2("7.10 Alternative ML-GP combinations and a dynamic portfolio");
    const Mo = PF.modes;
    const mainKey = { ML: ML1, GP: GP, "Filter (AND)": HY1 };
    const plc = (k) => (SC && SC.placebo[k]) ? `${f2(SC.placebo[k].shift_pct)} (p = ${f3(SC.placebo[k].shift_wilcoxon_p)})`
      : (mainKey[k] ? `${f2(K.placebo[mainKey[k]].shift_pct)} (p = ${f3(K.placebo[mainKey[k]].shift_wilcoxon_p)})` : "-");
    p("Besides the filter (hold only when ML and GP agree), two other combinations were fixed in advance and evaluated on the same out-of-sample signals: the union (hold when either is long) and a soft vote (hold half a position when only one is long, a full position when both are).");
    caption("Table 7.13. Combination modes, per-stock mean over ten stocks and three seeds (reduced setting).");
    table(["Mode", "Sharpe", "Time in market", "vs ML: diff.", "Wilcoxon p", "Better on", "Placebo pct. (shift)"], [1700, 900, 1200, 1100, 1100, 1000, 1500],
      ["ML", "GP", "Filter (AND)", "Union (OR)", "Soft vote"].map((k) => [k, f2(Mo[k].sharpe), pct(Mo[k].exposure),
        k === "ML" ? "-" : sgn(Mo[k].vs_ML_diff), k === "ML" ? "-" : f3(Mo[k].vs_ML_p), k === "ML" ? "-" : `${Mo[k].vs_ML_better_on} of 10`, plc(k)]));
    p(`The union has a higher Sharpe ratio than ML on every stock (${sgn(Mo["Union (OR)"].vs_ML_diff)}, p = ${f3(Mo["Union (OR)"].vs_ML_p)}), but it is also in the market ${pct(Mo["Union (OR)"].exposure)} of the time.${SC ? ` Against its own placebo it ranks at the ${f2(SC.placebo["Union (OR)"].shift_pct)} percentile (p = ${f3(SC.placebo["Union (OR)"].shift_wilcoxon_p)}), so its advantage comes from exposure to a rising market, not from timing.` : ""} This is an example of why exposure-matched baselines are necessary.`);
    const Pp = PF.portfolio;
    const rows = ["ML", "GP", "Filter (AND)", "Union (OR)", "Soft vote", "Buy & hold"].map((s) => {
      const e = Pp[`${s} | equal`], v = Pp[`${s} | inverse_vol`];
      return [s, f2(e.sharpe), pct(e.cagr), pct(e.maxdd), pct(e.exposure), f2(v.sharpe)];
    });
    p("Dynamic portfolio. Each day, capital is split equally (or in inverse proportion to each stock's trailing 63-day volatility) over the stocks whose signal is long, and the rest is held in cash. Costs are charged on every change of weight. The benchmark is an equal-weight portfolio of the ten stocks, rebalanced daily.");
    caption("Table 7.14. Dynamic ten-stock portfolios (mean over seeds, net of costs).");
    table(["Signal", "Sharpe (equal weight)", "CAGR", "Max drawdown", "Avg. invested", "Sharpe (inverse vol.)"], [1800, 1500, 1100, 1300, 1300, 1600], rows);
    p(`Diversification raises every Sharpe ratio, because the stocks are not perfectly correlated, but the ranking is unchanged. The equal-weight buy-and-hold portfolio reaches ${f2(Pp["Buy & hold | equal"].sharpe)}. The best signal-driven portfolios (GP ${f2(Pp["GP | equal"].sharpe)}, union ${f2(Pp["Union (OR) | equal"].sharpe)}) stay below it, while GP has a shallower drawdown (${pct(Pp["GP | equal"].maxdd)} versus ${pct(Pp["Buy & hold | equal"].maxdd)}). Inverse-volatility weighting does not help.`);
  }

  // ---- 5.12 news sentiment
  const NW = J("news_ablation.json"), NC = J("news_coverage.json");
  if (NW) {
    h2("7.11 News sentiment with FinBERT");
    p(`Headlines for the ten stocks were extracted from the public FNSPID financial-news corpus (Dong et al., 2024) and scored with FinBERT (Araci, 2019), which gives each headline a probability of being positive, negative or neutral. The daily score of a stock is the mean of P(positive) - P(negative) over its headlines. A headline counts for day t only if it was published before 20:00 UTC on day t; headlines without a time of day are moved to the next trading day. Features are the daily score, its 5- and 21-day averages and the number of headlines.${NC ? ` In total ${NC.total_headlines.toLocaleString("en-US")} unique headlines were scored; coverage differs strongly by stock (${NC.summary.map((r) => `${r.ticker} ${r.first.slice(0, 4)}-${r.last.slice(0, 4)}`).join(', ')}), so for several stocks news is observed in only part of the test period.` : ""} The main run was repeated with these features added for both ML and GP (GP receives the 5-day average score as an extra terminal), with the same seeds and the reduced GP setting.`);
    caption(`Table 7.15. Adding news sentiment (${NW.seeds} seeds): mean Sharpe ratio and ML AUC.`);
    table(["Feature set", "ML (corrected)", "GP only", "Hybrid (corrected)", "ML AUC (Up)"], [3300, 1450, 1450, 1450, 1350],
      [["Without news (main run)", "full"], ["With news sentiment", "with_news"]].map(([l, k]) => [l, f2(NW[k].ML), f2(NW[k].GP), f2(NW[k].Hybrid), f3(NW[k].auc)]));
    const dn = (c) => NW.with_news[`${c}_minus_full`];
    p(`Adding news sentiment changes the Sharpe ratio by ${sgn(dn("ML").diff)} for ML (p = ${f3(dn("ML").p_wilcoxon)}), ${sgn(dn("GP").diff)} for GP (p = ${f3(dn("GP").p_wilcoxon)}) and ${sgn(dn("Hybrid").diff)} for the hybrid (p = ${f3(dn("Hybrid").p_wilcoxon)}), and the AUC by ${sgn(dn("auc").diff)}.${NW.news_rules_share !== undefined ? ` News terminals appear in ${pct(NW.news_rules_share)} of the evolved rules.` : ""} None of these differences is close to significant: the Sharpe changes are within a few hundredths, each strategy improves on only a minority of stocks, and the AUC gain of about 0.002 is negligible. The GP rarely selects the news terminal even when it is available. In this setting, headline sentiment from FinBERT does not add usable information for 5-day trend prediction. Two caveats limit this conclusion: news coverage in the corpus is uneven (for some stocks only one or two of the test years have headlines), and the daily average of headline sentiment is a coarse summary; event-level or intraday use of news may behave differently.`);
  }

  // ---- 5.13 model families
  const MM = J("..", "ml_models_3seeds.json") || J("..", "ml_models.json");
  if (MM) {
    h2("7.12 Other model families and hyper-parameter tuning");
    const S = MM.summary, ord = ["lgbm", "lgbm_tuned", "rf", "lstm", "transformer"].filter((m) => S[m]);
    const NM = { lgbm: "LightGBM (fixed settings)", lgbm_tuned: "LightGBM, tuned with Optuna", rf: "Random Forest", lstm: "LSTM", transformer: "Transformer encoder" };
    p(`To check that the result is not specific to LightGBM, the 5-day classifier was replaced by other model families under the same folds (${MM.seeds ? `seeds ${MM.seeds.join(", ")}; per stock, results are averaged over seeds` : `seed ${MM.seed}`}). The tuned LightGBM selects its hyper-parameters with Optuna (20 trials, TPE sampler) on an inner validation split: the last 20% of each training window, after a 21-day gap. The test block is never used for tuning. The LSTM and the Transformer read the last 20 days of the features, standardized with training statistics, and use early stopping on an inner validation split.`);
    caption("Table 7.16. ML model families, 5-day label, mean over ten stocks.");
    table(["Model", "AUC (Up)", "Sharpe", "Time in market", "Placebo pct. (shift)", "Sharpe vs LightGBM (p)"], [2600, 1000, 1000, 1300, 1500, 1800],
      ord.map((m) => [NM[m], f3(S[m].auc_up), f2(S[m].sharpe), pct(S[m].exposure), f2(S[m].shift_pct), m === "lgbm" ? "-" : `${sgn(S[m].sharpe_vs_lgbm_diff)} (${f3(S[m].sharpe_vs_lgbm_p)})`]));
    const aucs = ord.map((m) => S[m].auc_up);
    const M1 = MM.seeds ? J("..", "ml_models.json") : null;
    const seedMean = (m, k) => (MM.seeds || []).map((s) => { const r = MM.rows.filter((x) => x.model === m && Number(x.seed) === s); return r.reduce((a, x) => a + x[k], 0) / r.length; });
    const lo = (a) => Math.min(...a), hi = (a) => Math.max(...a);
    if (M1 && M1.summary.lstm) {
      const la = seedMean("lstm", "auc_up"), lp = seedMean("lstm", "shift_pct");
      p(`No model family changes the picture. Averaged over three seeds, all AUCs lie between ${f3(lo(aucs))} and ${f3(hi(aucs))}. With the first seed alone the LSTM came closest to a signal (AUC ${f3(M1.summary.lstm.auc_up)}, p = ${f3(M1.summary.lstm.auc_up_vs_lgbm_p)} against LightGBM, placebo percentile ${f2(M1.summary.lstm.shift_pct)}), so the comparison was repeated with two more seeds. Over three seeds the LSTM AUC is ${f3(S.lstm.auc_up)} (higher than LightGBM on ${S.lstm.auc_up_vs_lgbm_better_on} of 10 stocks, p = ${f3(S.lstm.auc_up_vs_lgbm_p)}), its Sharpe ratio of ${f2(S.lstm.sharpe)} is higher than that of LightGBM on only ${S.lstm.sharpe_vs_lgbm_better_on} of 10 stocks (p = ${f3(S.lstm.sharpe_vs_lgbm_p)}), and its placebo percentile is ${f2(S.lstm.shift_pct)}. The LSTM is also the least stable model: its mean AUC over the stocks ranges from ${f3(lo(la))} to ${f3(hi(la))} across seeds (s.d. ${f3(S.lstm.auc_up_sd_over_seeds)}, against ${f3(S.lgbm.auc_up_sd_over_seeds)} for LightGBM), and its placebo percentile from ${f2(lo(lp))} to ${f2(hi(lp))}. The single-seed lead therefore did not replicate. With four comparisons against LightGBM, none of the differences is significant, even before a Bonferroni correction (threshold 0.0125).`);
    } else {
      p(`No model family changes the picture. All AUCs lie between ${f3(lo(aucs))} and ${f3(hi(aucs))}. The LSTM comes closest to a signal: AUC ${f3(S.lstm.auc_up)} (higher than LightGBM on ${S.lstm.auc_up_vs_lgbm_better_on} of 10 stocks, p = ${f3(S.lstm.auc_up_vs_lgbm_p)}). With four comparisons against LightGBM, none of the differences is significant after a Bonferroni correction (threshold 0.0125).`);
    }
    p(`Optuna tuning raises the LightGBM Sharpe ratio by ${f2(S.lgbm_tuned.sharpe_vs_lgbm_diff)} (p = ${f3(S.lgbm_tuned.sharpe_vs_lgbm_p)}) without a meaningful AUC change, mainly by lowering time in market. Every model family stays well below buy-and-hold, so the negative ML result is not an artifact of the choice of LightGBM or of untuned hyper-parameters.`);
  }


  // ---- 7.13 attention and social media
  const SO = J("social_ablation.json"), SCOV = J("social_coverage.json");
  if (SO) {
    h2("7.13 Investor attention and social media");
    p("Three further sources were added to test the proposal's search-interest and social-media components. (i) Google Trends: weekly U.S. search interest for 'TICKER stock' (2013-2023); because each five-year request is normalized separately, we use abnormal interest relative to the previous eight weeks of the same request, and a week is used only after it has ended. (ii) Wikipedia: daily English page views of each company's article from July 2015, as abnormal views relative to the trailing 63 days and the five-day change; the views of a day are used from the next trading day. (iii) Twitter: about 2.5 million tweets on AAPL, MSFT and GOOGL from 2015-2019 (a public research dataset), scored with VADER; a tweet counts for day t only if posted before 20:00 UTC. Outside each source's coverage the features are missing, so the coverage rule excludes them where they are not observed. Rebuilding all features from data truncated at a cut-off date reproduces every value up to that date, which confirms that they are causal. GP receives abnormal Wikipedia views, abnormal search interest and five-day tweet sentiment as extra terminals.");
    caption(`Table 7.17. Adding attention and social-media features (${SO.seeds} seeds): mean Sharpe ratio and ML AUC.`);
    table(["Feature set", "ML (corrected)", "GP only", "Hybrid (corrected)", "ML AUC (Up)"], [3300, 1450, 1450, 1450, 1350],
      [["Without (main run)", "full"], ["With attention and social media", "with_social"]].map(([l, k]) => [l, f2(SO[k].ML), f2(SO[k].GP), f2(SO[k].Hybrid), f3(SO[k].auc)]));
    const ds = (c) => SO.with_social[`${c}_minus_full`];
    p(`Adding these features changes the Sharpe ratio by ${sgn(ds("ML").diff)} for ML (p = ${f3(ds("ML").p_wilcoxon)}), ${sgn(ds("GP").diff)} for GP (p = ${f3(ds("GP").p_wilcoxon)}) and ${sgn(ds("Hybrid").diff)} for the hybrid (p = ${f3(ds("Hybrid").p_wilcoxon)}), and the AUC by ${sgn(ds("auc").diff)}.${SO.extra_rules_share !== undefined ? ` The new terminals appear in ${pct(SO.extra_rules_share)} of the evolved rules.` : ""} None of the changes is significant. The point estimates are mixed: slightly higher for ML, lower for GP (the bootstrap interval for GP lies below zero, but the Wilcoxon test is not significant) and lower for the hybrid, and the AUC does not move. Even though the GP selects the new terminals in a fifth of its rules, they do not improve its trading results. We therefore find no evidence that search interest, page views or tweet sentiment add predictive value beyond the technical and market-level inputs in this setting. The tweet data cover only three stocks and five years, so this is a weaker test for Twitter than for the two attention measures.`);
  }

  return B;
};
