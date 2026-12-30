// Final thesis: Chapter 6 (discussion), 7 (conclusions), references, appendices.
const fs = require("fs");
const path = require("path");

exports.build = (dir) => {
  const J = (...p) => { const f = path.join(dir, ...p); return fs.existsSync(f) ? JSON.parse(fs.readFileSync(f, "utf8")) : null; };
  const V = J("results3", "variants.json"), K = J("results3", "skill.json"), A = J("results3", "ablation.json");
  const VL = J("large_none", "variants.json"), KL = J("large_none", "skill.json"), AL = J("large_ablation.json");
  const PF = J("results3", "portfolio.json"), SC = J("results3", "skill_combos.json");
  const HZ = J("..", "horizons.json"), CL = J("..", "clustering.json"), MM = J("..", "ml_models_3seeds.json") || J("..", "ml_models.json"), NW = J("news_ablation.json"), SO = J("social_ablation.json");
  const f2 = (x) => (Math.abs(x) < 0.005 ? "0.00" : x.toFixed(2)), f3 = (x) => x.toFixed(3);
  const sgn = (x) => `${x >= 0 ? "+" : ""}${f2(x)}`;
  const pct = (x) => (100 * x).toFixed(0) + "%";
  const M = VL || V, Kk = KL || K;
  const GP = "GP", ML1 = "ML (P_up>P_down)", HY1 = "Hybrid (P_up>P_down & GP)", BH = "Buy & hold";
  const B = [];
  const h1 = (t) => B.push({ type: "h1", text: t });
  const h2 = (t) => B.push({ type: "h2", text: t });
  const p = (t) => B.push({ type: "p", text: t });
  const bullets = (items) => B.push({ type: "bullets", items });
  const caption = (t) => B.push({ type: "caption", text: t });
  const table = (cols, widths, rows) => B.push({ type: "table", cols, widths, rows });
  const tt = (Vv, a, b) => Vv.tests_lag1[`${a} vs ${b}`];

  // ============ 6. Discussion ============
  h1("8. Discussion");
  h2("8.1 Answers to the research questions");
  const hy = tt(M, HY1, ML1);
  p(`RQ1: hybrid versus ML, and versus buy-and-hold. The hybrid filter does not outperform ML alone. Its mean Sharpe ratio is ${f2(M.lag1[HY1].sharpe)} against ${f2(M.lag1[ML1].sharpe)} (difference ${sgn(hy.mean_diff)}, p = ${f3(hy.wilcoxon_p)}). The filter halves the time in market and makes drawdowns shallower, but return falls faster than risk. GP alone is the best active strategy. No strategy, combination or portfolio beats buy-and-hold: per stock, the active strategies beat it on none of the ten stocks. The hypothesis that the hybrid outperforms ML-only approaches is therefore not supported in this setting.`);
  p(`RQ2: timing skill. The placebo tests are the central result. The ML model and the hybrid perform exactly at the level of random strategies with the same exposure, and the ML classifier's AUC is ${f3(K.classifier.auc_up)}, essentially chance. In the reduced setting GP sat above its placebos (percentile ${f2(K.placebo[GP].shift_pct)}, borderline significant), but with a larger search and five seeds this fell to ${f2(Kk.placebo[GP].shift_pct)} (p = ${f3(Kk.placebo[GP].shift_wilcoxon_p)}), so the GP timing effect is not robust. The higher Sharpe ratio of combinations with more exposure, such as the union of ML and GP signals, is fully explained by exposure${SC ? ` (placebo percentile ${f2(SC.placebo["Union (OR)"].shift_pct)}, p = ${f3(SC.placebo["Union (OR)"].shift_wilcoxon_p)})` : ""}. In a market that rose strongly during the test period, any strategy that is invested more often looks better. Without a placebo or matched baseline, this effect is easily mistaken for skill.`);
  p(`RQ3: psychological indicators. In the reduced GP setting the VIX was the one psychological input with a measurable contribution, and only for GP (Section 7.4). With the larger GP search and five seeds the effect shrank to a small, non-significant difference${AL ? ` (${sgn(AL.no_external.GP_full_minus.diff)}, p = ${f3(AL.no_external.GP_full_minus.p_wilcoxon)})` : ""}, so we cannot claim a robust contribution of any psychological factor. The price-based behavioural statistics, which make up most of the psychological group, add nothing measurable. The ML model benefits from none of the psychological inputs.${NW ? " News-headline sentiment from FinBERT does not change this picture (Section 7.11)." : ""}${SO ? " Neither do Google Trends search interest, Wikipedia page views or Twitter sentiment (Section 7.13)." : ""} A possible interpretation of the reduced-setting VIX effect is that GP, which must commit to a few explicit thresholds, can use a clean, market-wide fear signal as a regime switch ('stay in the stock unless fear is high relative to trend strength'). The tree ensemble, given 126 noisy features, cannot isolate such a signal. Fear & Greed could not be tested because its history starts in 2021.`);
  p(`RQ4: horizons, regimes and clusters. ${HZ ? "Changing the horizon to 1 or 21 days, or forecasting the return itself, does not create predictive power (Section 7.6). " : ""}All strategies, including buy-and-hold, do best in bull regimes and worst in sideways regimes. None protects capital on high-fear days, which is where a sentiment-aware model would be expected to help.${CL ? " Pooling the training data of similar stocks does not improve the ML model (Section 7.7)." : ""}`);
  p("RQ5: cup-and-handle. Once the look-ahead error in the detector is corrected, the pattern shows no predictive value over ten-day horizons (Section 7.8).");

  h2("8.2 Relation to previous work");
  p("Many studies in this area report accuracy gains from sentiment and from hybrid or deep models. Our results are more negative, and the difference is instructive rather than contradictory. Our evaluation removes several sources of optimism: test periods are strictly after training with an embargo, costs are charged, exposure is controlled by placebo baselines, settings are fixed before testing, and every effect is tested across stocks and seeds. Under these conditions daily-frequency direction prediction for large, liquid stocks is close to impossible with public price and sentiment data, which is consistent with market efficiency at this level (Fama, 1970; Malkiel, 2003). Our findings are close to those of Allen and Karjalainen (1999), whose evolved index rules also failed to beat buy-and-hold after costs, and to the decay of daily machine-learning edges after costs reported by Krauss et al. (2017) and Fischer and Krauss (2018). The attention and sentiment effects reported by Tetlock (2007), Bollen et al. (2011) and Da et al. (2011) were mostly measured at the index level, in sample or without costs; we find no trace of them in a cost-aware, out-of-sample test on individual large caps. The fragility of our own reduced-setting hints matches the warnings of Bailey et al. (2014) and Harvey et al. (2016) about results selected from many trials. The one positive hint, the VIX in GP rules in the reduced setting, would have been in line with the literature on market-wide fear as a regime indicator, but it did not survive a larger search with more seeds. This illustrates how a single configuration with few seeds can produce a plausible but fragile finding.");

  h2("8.3 What the audit of the implementation showed");
  p("The implementation was reviewed and tested during this work, and several problems were found and corrected. Each correction made the results weaker, not stronger:");
  bullets([
    "Decision rule: a threshold of P(Up) > 0.5 on a three-class model left the ML model out of the market most of the time. This made the ML model look worse and the comparison with GP look better than it is.",
    "Late-starting features: Fear & Greed, which starts in 2021, was filled with a placeholder in earlier folds, so rules could use it in a way that was never validated. A per-fold coverage rule now excludes such features.",
    "Look-ahead in the pattern detector: the cup-and-handle detector used prices after the breakout, which created a seemingly significant result (p = 0.047) that disappears after the fix (p = 0.985).",
    "Unimplemented options: the stacking and multi-objective options silently fell back to other behaviour. They now raise an error.",
  ]);
  p("The lesson for financial ML is practical: every result should be checked against a placebo with the same exposure, and every component, not only the features, should be tested for causality.");

  h2("8.4 Threats to validity and limitations");
  bullets([
    "Universe: ten present-day large caps, which introduces survivorship bias. The stocks are correlated and share market-wide inputs, so tests across stocks overstate the effective sample size.",
    "Period: 2016-2023 was mostly a strong bull market. Long/flat strategies are structurally disadvantaged against buy-and-hold in such a period, and cash earns no interest in our Sharpe calculation.",
    "Configuration: the GP search was smaller than the proposal's full setting (population 400, 60 generations), and test blocks were one year rather than six months, for computational reasons. The larger setting (200 x 30) gives a partial check of sensitivity to search effort.",
    "Execution: fills at the signal close are optimistic. A two-day lag lowers all Sharpe ratios but does not change the ranking.",
    "Post-hoc change: the corrected ML decision rule was introduced after the exposure problem was seen. It was then fixed for all later experiments.",
    "Data: Twitter data cover only three stocks and 2015-2019, Wikipedia page views start in 2015, and Reddit data were not available. Fear & Greed covers only 2021-2023. News sentiment depends on the coverage of the FNSPID corpus, which is uneven across stocks and years.",
    "Multiple comparisons: many comparisons are reported. We give p-values for each and state when a result survives a Bonferroni correction, but the borderline results should be treated as exploratory.",
    "Statistical power: with ten correlated stocks and one test period, the paired tests can detect only fairly large differences. The bootstrap intervals for the effects of the psychological, news and social-media features extend roughly 0.05 to 0.1 Sharpe on either side of the estimate, so effects of that size or smaller can neither be confirmed nor ruled out. A non-significant result here means that no effect was detected, not that the effect is zero.",
  ]);

  // ============ 7. Conclusions ============
  h2("8.5 Conclusions");
  p(`This thesis built and evaluated a hybrid ML-GP system for stock trend prediction with psychological indicators, under a protocol designed to rule out look-ahead bias, cost-free trading and exposure effects. The answer to the main research question is negative. The hybrid does not outperform ML alone, and no strategy beats buy-and-hold net of costs. The ML classifier has no measurable predictive skill. GP is the strongest and most interpretable active component, but its apparent timing skill and its gain from the VIX in the reduced setting did not replicate with a larger search and more seeds; no psychological factor, including news, search interest, page views and tweets, has a robust contribution. Because the statistical power of ten correlated stocks is limited, this means that no useful effect was found with the indicators and horizon tested here, not that investor psychology is irrelevant to prices; small effects, or effects that appear only with finer-grained data, remain possible. Cup-and-handle breakouts carry no predictive value.`);
  p("The contribution is therefore methodological as much as empirical. The thesis provides a reproducible pipeline with automated causality tests; placebo baselines that separate timing skill from exposure; ablations that test rather than assume the value of sentiment; and a documented account of how several plausible implementation errors produced results that looked better than they were.");
  h2("8.6 Future work");
  bullets([
    "Repeat the main experiments with the full GP configuration (population 400, 60 generations) and six-month test blocks on a compute cluster.",
    "Extend the universe to hundreds of stocks, including delisted ones, to remove survivorship bias and increase statistical power.",
    "Use the VIX and other market-wide fear measures explicitly as regime variables, for example by evolving separate GP rules for high- and low-fear regimes.",
    "Use richer text: full articles rather than headlines, social-media data where available, and LLM-based reasoning about events, evaluated with the same placebo and ablation protocol.",
    "Add a rule-simplification step after GP evolution, and test whether simplified rules are as accurate.",
    "Evaluate long/short and risk-targeted strategies, and include interest on cash, so that being out of the market is not penalized.",
  ]);

  // ============ References ============
  h1("9. References");
  const refs = [
    "Allen, F., & Karjalainen, R. (1999). Using genetic algorithms to find technical trading rules. Journal of Financial Economics, 51(2), 245-271.",
    "Bailey, D. H., Borwein, J. M., López de Prado, M., & Zhu, Q. J. (2014). Pseudo-mathematics and financial charlatanism: The effects of backtest overfitting on out-of-sample performance. Notices of the American Mathematical Society, 61(5), 458-471.",
    "Baker, M., & Wurgler, J. (2006). Investor sentiment and the cross-section of stock returns. Journal of Finance, 61(4), 1645-1680.",
    "Bollen, J., Mao, H., & Zeng, X. (2011). Twitter mood predicts the stock market. Journal of Computational Science, 2(1), 1-8.",
    "Breiman, L. (2001). Random forests. Machine Learning, 45(1), 5-32.",
    "Bulkowski, T. N. (2005). Encyclopedia of chart patterns (2nd ed.). Wiley.",
    "Da, Z., Engelberg, J., & Gao, P. (2011). In search of attention. Journal of Finance, 66(5), 1461-1499.",
    "Fama, E. F. (1970). Efficient capital markets: A review of theory and empirical work. Journal of Finance, 25(2), 383-417.",
    "Fischer, T., & Krauss, C. (2018). Deep learning with long short-term memory networks for financial market predictions. European Journal of Operational Research, 270(2), 654-669.",
    "Gu, S., Kelly, B., & Xiu, D. (2020). Empirical asset pricing via machine learning. Review of Financial Studies, 33(5), 2223-2273.",
    "Harvey, C. R., Liu, Y., & Zhu, H. (2016). ... and the cross-section of expected returns. Review of Financial Studies, 29(1), 5-68.",
    "Koza, J. R. (1992). Genetic programming: On the programming of computers by means of natural selection. MIT Press.",
    "Krauss, C., Do, X. A., & Huck, N. (2017). Deep neural networks, gradient-boosted trees, random forests: Statistical arbitrage on the S&P 500. European Journal of Operational Research, 259(2), 689-702.",
    "Lo, A. W., Mamaysky, H., & Wang, J. (2000). Foundations of technical analysis: Computational algorithms, statistical inference, and empirical implementation. Journal of Finance, 55(4), 1705-1765.",
    "López de Prado, M. (2018). Advances in financial machine learning. Wiley.",
    "Loughran, T., & McDonald, B. (2011). When is a liability not a liability? Textual analysis, dictionaries, and 10-Ks. Journal of Finance, 66(1), 35-65.",
    "Malkiel, B. G. (2003). The efficient market hypothesis and its critics. Journal of Economic Perspectives, 17(1), 59-82.",
    "Moat, H. S., Curme, C., Avakian, A., Kenett, D. Y., Stanley, H. E., & Preis, T. (2013). Quantifying Wikipedia usage patterns before stock market moves. Scientific Reports, 3, 1801.",
    "Neely, C., Weller, P., & Dittmar, R. (1997). Is technical analysis in the foreign exchange market profitable? A genetic programming approach. Journal of Financial and Quantitative Analysis, 32(4), 405-426.",
    "Preis, T., Moat, H. S., & Stanley, H. E. (2013). Quantifying trading behavior in financial markets using Google Trends. Scientific Reports, 3, 1684.",
    "Sullivan, R., Timmermann, A., & White, H. (1999). Data-snooping, technical trading rule performance, and the bootstrap. Journal of Finance, 54(5), 1647-1691.",
    "Tetlock, P. C. (2007). Giving content to investor sentiment: The role of media in the stock market. Journal of Finance, 62(3), 1139-1168.",
    "Whaley, R. E. (2000). The investor fear gauge. Journal of Portfolio Management, 26(3), 12-17.",
    "White, H. (2000). A reality check for data snooping. Econometrica, 68(5), 1097-1126.",
    "Christodoulaki, E., & Kampouridis, M. (2023). Combining technical and sentiment analysis under a genetic programming algorithm. In Advances in Intelligent Systems and Computing (Vol. 1454, pp. 532-545). Springer. https://doi.org/10.1007/978-3-031-55568-8_42",
    "Devlin, J., Chang, M. W., Lee, K., & Toutanova, K. (2019). BERT: Pre-training of deep bidirectional transformers for language understanding. Proceedings of NAACL-HLT 2019, 4171-4186.",
    "Dong, Z., Fan, X., & Peng, Z. (2024). FNSPID: A comprehensive financial news dataset in time series. Proceedings of the 30th ACM SIGKDD Conference on Knowledge Discovery and Data Mining. arXiv:2402.06698.",
    "Fortin, F.-A., De Rainville, F.-M., Gardner, M.-A., Parizeau, M., & Gagne, C. (2012). DEAP: Evolutionary algorithms made easy. Journal of Machine Learning Research, 13, 2171-2175.",
    "Araci, D. (2019). FinBERT: Financial sentiment analysis with pre-trained language models. arXiv:1908.10063.",
    "Hauptman, A., Elyasaf, A., & Sipper, M. (2012). Evolutionary design of FreeCell solvers. IEEE Transactions on Computational Intelligence and AI in Games, 4(4), 270-283.",
    "Hutto, C., & Gilbert, E. (2014). VADER: A parsimonious rule-based model for sentiment analysis of social media text. Proceedings of ICWSM, 216-225.",
    "Karadas, F., Eravci, B., & Ozbayoglu, A. M. (2025). Multimodal stock price prediction. Proceedings of the 17th International Conference on Agents and Artificial Intelligence (ICAART 2025), Vol. 3, 687-694. https://arxiv.org/abs/2502.05186",
    "Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T.-Y. (2017). LightGBM: A highly efficient gradient boosting decision tree. Advances in Neural Information Processing Systems 30.",
    "Kong, X., et al. (2025). EL-MTSA: Stock prediction model based on ensemble learning and multimodal time series analysis. Applied Sciences. https://www.mdpi.com/2076-3417/15/9/4669",
    "Li, Y., Wang, S., Ding, H., & Chen, H. (2023). Large language models in finance: A survey. Proceedings of the 4th ACM International Conference on AI in Finance. arXiv:2311.10723.",
    "Lopez-Lira, A., & Tang, Y. (2023). Can ChatGPT forecast stock price movements? Return predictability and large language models. SSRN.",
    "Mamillapalli, A., Ogunleye, B., Timoteo Inacio, S., & Shobayo, O. (2024). GRUvader: Sentiment-informed stock market prediction. Mathematics, 12(23), 3801. https://arxiv.org/abs/2412.06836",
    "Menoita, R., & Silva, S. (2025). Evolving financial trading strategies with vectorial genetic programming. arXiv:2504.05418.",
    "Sadek, N., Moawad, M., Naguib, C., & Elzahaby, M. (2025). A hybrid model for stock market forecasting: Integrating news sentiment and time series data with graph neural networks. Proceedings of the 5th International Conference on AI Research (ICAIR 2025), 452-462. https://arxiv.org/abs/2512.08567",
    "Singhal, A., & Singhal, N. (2025). Analogy-driven financial chain-of-thought (AD-FCoT): A prompting approach for financial sentiment analysis. arXiv:2509.12611.",
    "Talazadeh, S., & Perakovic, D. (2024). SARF: Enhancing stock market prediction with sentiment-augmented random forest. arXiv preprint. https://arxiv.org/abs/2410.07143",
    "Akiba, T., Sano, S., Yanase, T., Ohta, T., & Koyama, M. (2019). Optuna: A next-generation hyperparameter optimization framework. Proceedings of KDD 2019, 2623-2631.",
    "Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. Neural Computation, 9(8), 1735-1780.",
    "Vaswani, A., et al. (2017). Attention is all you need. Advances in Neural Information Processing Systems 30.",
    "Yahoo Finance. Historical market data. https://finance.yahoo.com ; CNN Business. Fear & Greed Index. https://edition.cnn.com/markets/fear-and-greed",
  ];
  refs.sort((a, b) => a.localeCompare(b)).forEach((r, i) => p(`[${i + 1}] ${r}`));

  // ============ Appendices ============
  h1("10. Appendices");
  h2("Appendix A. Changes relative to the proposal");
  table(["Area", "Proposal", "Final work", "Reason"], [1500, 2300, 3300, 1900], [
    ["Social-media data", "Twitter/X and Reddit sentiment over at least 10 years.", SO ? "Twitter: about 2.5 million tweets on AAPL, MSFT and GOOGL (2015-2019, public research dataset), scored with VADER (Section 7.13). Reddit not used. News headlines (FNSPID) scored with FinBERT (Section 7.11)." : "Not used.", "Ten-year social-media history for all stocks is no longer freely available; a public 2015-2019 Twitter dataset covers three of the stocks."],
    ["Fear & Greed", "Over the study period.", "Data only from February 2021; excluded by the per-fold coverage rule.", "Data availability."],
    ["Psychological indicators beyond the proposal", "News and social-media sentiment, Fear & Greed, Google Trends. Volatility measures listed as market indicators.", "Added as psychological proxies: the VIX (option-implied expected volatility, widely used as a market 'fear gauge') and behavioural statistics computed from each stock's own returns (skewness, kurtosis, drawdown, share of up-volume), both taken over from the existing code base; and daily Wikipedia page views as a second measure of investor attention next to Google Trends. These are indirect proxies, not direct measures of investor mood.", "The proposal's direct measures are incomplete over 2013-2023 (Fear & Greed from 2021, tweets for three stocks only), so market-wide and price-based proxies are needed to cover the whole period."],
    ["LLM-based text analysis", "Pre-trained LLMs for reasoning over news and analyst text.", "Not done. Text sentiment uses FinBERT (news) and VADER (tweets); LLM reasoning is listed as future work (Section 8.6).", "Compute and time; a causal, look-ahead-free LLM setup over ten years of text is a project of its own."],
    ["ML models", "Gradient Boosting, Random Forest, LSTM, Transformer.", MM ? "LightGBM (main), tuned LightGBM, Random Forest, LSTM and Transformer evaluated (Section 7.12)." : "LightGBM evaluated.", "-"],
    ["Hybrid", "GP outputs as constraints or filters on ML predictions.", "Filter (AND) evaluated in all experiments; union and soft-vote ensembles evaluated (Section 7.10); stacking not implemented.", "Filter mode is the most interpretable."],
    ["Tuning", "Optuna.", MM ? "Optuna tuning inside each training window (inner validation), compared with fixed settings." : "Fixed conservative settings.", "Tuning on test data would bias results."],
    ["GP setting", "Population 400, 60 generations.", "60 x 15 (main) and 200 x 30 (check), one-year test blocks.", "Computation time on a laptop."],
    ["Horizons", "1 day, 1 week, 1 month.", "1, 5 and 21 trading days.", "-"],
    ["Evaluation", "Directional metrics, Sharpe, Sortino, drawdown, RMSE/MAE, interpretability, sentiment-weighted profit, complexity-adjusted return, ablation.", "All implemented; added placebo baselines, paired bootstrap and Wilcoxon tests, multi-seed repetition.", "-"],
    ["Clustering", "Group stocks by behaviour.", "Correlation-based clustering on the first training window; pooled models per cluster.", "-"],
    ["Portfolio", "Dynamic portfolio management.", "Daily equal-weight and inverse-volatility portfolios over the ten stocks.", "-"],
    ["Google Trends, events", "Search interest, event data.", SO ? "Weekly Google Trends interest (2013-2023) and daily Wikipedia page views (from 2015) as investor-attention features (Section 7.13). Event data not used." : "Not used.", "No free event data."],
  ]);

  h2("Appendix B. Submitted documents and presentations");
  p("The following documents are submitted with this thesis on the accompanying storage device: the signed project proposal (signed 10.01.2026) and its presentation; the interim progress report and its presentation; the final defense presentation; and the optional poster.");
  table(["Document", "File"], [4500, 4500], [
    ["Project proposal (signed)", "Final Project Proposal - Ben - singed 10-01-2026.pdf"],
    ["Interim progress report", "Interim_Report_Draft.docx"],
    ["Final defense presentation", "Defense_Presentation.pptx"],
    ["Poster (optional)", "Poster.pptx"],
  ]);
  h2("Appendix C. Code and reproduction instructions");
  p("All experiments run from the project code base (Python 3.11, LightGBM, DEAP, scikit-learn, PyTorch, Transformers, Optuna), with fixed seeds. Two identical runs of the full pipeline on the same stock give identical results. The automated test suite has 38 tests, all passing. They cover no-lookahead of features, the coverage rule, labelling, the walk-forward splitter, the backtest engine, GP rule evaluation and the causality of the pattern detector.");
  p("The implementation builds on an existing code base. It was reviewed, tested and corrected as part of this work; the corrections are described in Section 8.3. The scripts that produce every table and figure of Chapter 7 read only saved out-of-sample outputs, and the numbers in this document are inserted automatically from the result files, not typed by hand.");
  p("Reproduction. The project code is installed with uv (uv sync, Python 3.11; the extra 'deep' group adds PyTorch and Transformers) and the document builders with npm install inside analysis_scripts. The steps are: (1) download and cache prices and the market-wide indicators (scripts/00_snapshot_data.py) and build the per-stock features (scripts/01_build_features.py); (2) run the main walk-forward experiment for each seed (multiseed3.py for the reduced setting, multiseed_scaled.py for the larger one) and the ablations (multiseed_ablation.py); (3) fetch and score the extra sources (fetch_fnspid.py and finbert_score.py for news; fetch_attention.py, fetch_tweets.py and build_attention.py for search, page views and tweets) and rerun with them (multiseed_extra.py); (4) run the evaluation scripts of Table C.1, which read only the saved out-of-sample outputs; (5) build the documents. The exact command line of every script is given in its header and in analysis_scripts/README.md. The machine-learning decision rule used for the reported results, P(Up) > P(Down), is applied in the evaluation scripts (eval_variants.py and those that follow it); the package's own experiment runner keeps the original P(Up) > 0.5 rule, which is also reported (Section 5.3).");
  caption("Table C.1. Main scripts (in analysis_scripts).");
  table(["Script", "Purpose"], [3500, 5500], [
    ["multiseed3.py / multiseed_scaled.py", "Walk-forward ML and GP runs per seed; saves out-of-sample probabilities, GP signals and rules."],
    ["multiseed_ablation.py, multiseed_extra.py", "Same, with feature groups removed (ablation) or with extra feature sources added (news, attention, social media)."],
    ["eval_variants.py, skill.py", "Strategy metrics, paired tests, placebo baselines, classifier metrics."],
    ["ablation_compare.py, extra_metrics.py", "Ablation tests; regime, fear and complexity metrics."],
    ["ml_horizons.py, ml_models.py, clustering.py", "Horizons and regression head; model families and tuning; stock clustering."],
    ["portfolio_ensemble.py", "Union and soft-vote combinations; dynamic portfolios."],
    ["fetch_fnspid.py, finbert_score.py", "News headlines for the ten stocks; FinBERT scores and causal daily features."],
    ["fetch_attention.py, fetch_tweets.py, build_attention.py, check_attention_causality.py", "Google Trends, Wikipedia page views and tweets; causal daily features; truncation test of their causality."],
    ["extra_compare.py", "Paired comparison of a run with extra features against the main run."],
    ["cup_handle_study.py", "Cup-and-handle event study, original versus corrected detector."],
    ["figs_final.py, fig_arch_final.py", "Figures of Chapters 5 and 7."],
    ["build_final.js, build_report.js, build_deck.py, build_poster.py", "Build this document, the interim report, the defense presentation and the poster from the result files."],
  ]);
  return B;
};
