// Final thesis: result-independent chapters (1-4) as typed blocks.
const B = [];
const h1 = (t) => B.push({ type: "h1", text: t });
const h2 = (t) => B.push({ type: "h2", text: t });
const p = (t) => B.push({ type: "p", text: t });
const bullets = (items) => B.push({ type: "bullets", items });
const caption = (t) => B.push({ type: "caption", text: t });
const table = (cols, widths, rows) => B.push({ type: "table", cols, widths, rows });

// ============ 1. Introduction ============
h1("1. Introduction");
h2("1.1 Motivation");
p("Stock prices reflect economic conditions and company performance, but also investor psychology. Fear, greed, overconfidence and herding can push prices away from what fundamentals alone would justify, and periods of market stress are visible in measures such as the VIX volatility index. Machine-learning (ML) models capture non-linear patterns in numerical data, yet they are usually black boxes and rarely make explicit use of sentiment. Genetic Programming (GP), in contrast, evolves compact, human-readable rules, which is attractive whenever a trading decision has to be explained or audited.");
p("This thesis studies a white-box hybrid: a gradient-boosted ML classifier that predicts the direction of a stock, combined with a GP-evolved rule that a person can read, both fed with technical and psychological indicators. The aim is not to show that the market can be beaten. The aim is to measure carefully, net of trading costs and without look-ahead bias, what each component and each group of inputs actually adds, and to report negative results as clearly as positive ones.");

h2("1.2 Research questions");
p("The signed proposal states the research question as follows. Can a hybrid ML-GP model, using historical financial data and sentiment-based psychological indicators, outperform traditional ML-only approaches in predicting short- and medium-term stock-market trends, while remaining interpretable for practical trading? Furthermore, can specific stock behaviour patterns be identified and statistically tested, for example the predictive value of the cup-and-handle pattern?");
p("We split this into five operational questions, each answered by a specific experiment in Chapter 7:");
bullets([
  "RQ1. Does the hybrid (ML filtered by a GP rule) outperform ML alone, out of sample and net of costs? And do any of the strategies outperform buy-and-hold?",
  "RQ2. Do the strategies show genuine timing skill, or does their performance come from exposure to a rising market?",
  "RQ3. Do psychological indicators add predictive value, and if so, which ones and for which model?",
  "RQ4. How do the results depend on the prediction horizon (1, 5 and 21 trading days), on the market regime and on grouping similar stocks?",
  "RQ5. Does the cup-and-handle chart pattern predict above-average returns after a breakout?",
]);

h2("1.3 Objectives");
bullets([
  "Build a reproducible pipeline for data acquisition, feature engineering, labelling, model training and cost-aware backtesting, with automated tests against look-ahead bias.",
  "Implement and evaluate an ML model (LightGBM), a GP rule learner (DEAP) and their hybrid under a walk-forward protocol.",
  "Quantify uncertainty with multiple seeds, paired tests across stocks and placebo baselines.",
  "Test the contribution of psychological indicators through ablation.",
  "Evaluate horizons, regimes, stock clustering, regression error (RMSE/MAE) and a chart-pattern event study.",
]);

h2("1.4 Structure of the thesis");
p("Chapter 2 reviews related work and Chapter 3 states the contribution of this thesis. Chapter 4 describes the data. Chapter 5 presents the methodology: features, labels, models, the hybrid, the validation protocol and the statistical tests. Chapter 6 describes the experiments and Chapter 7 reports their results. Chapter 8 discusses the findings, answers the research questions, lists the limitations and concludes with directions for future work. The appendices list the changes relative to the proposal, the submitted documents, and the code and reproduction instructions.");

// ============ 2. Background and related work ============
h1("2. Literature Review");
p("This chapter reviews the five bodies of work this thesis builds on: the predictability of stock returns and the evidence on machine learning for direction prediction (Section 2.1); genetic programming for trading rules (Section 2.2); investor sentiment and attention as predictors (Section 2.3); chart patterns (Section 2.4); and the methodological literature on backtest overfitting, which motivates the evaluation design (Section 2.5). Section 2.6 positions the thesis against the closest recent studies.");

h2("2.1 Return predictability and machine learning");
p("The efficient-market hypothesis states that prices reflect available information, so that returns cannot be forecast systematically after costs (Fama, 1970). Its weak form, which concerns information in past prices, is the one tested by any technical or price-based model. Later surveys document many apparent exceptions, but also show that most of them are small, unstable over time or disappear after transaction costs (Malkiel, 2003). This sets a realistic prior for the thesis: for large, liquid stocks at daily to weekly horizons, any genuine predictability is expected to be weak.");
p("Machine learning entered this field because it can combine many weak, non-linear signals. Gu, Kelly and Xiu (2020) compare a broad range of models for predicting monthly U.S. stock returns and find that trees and neural networks outperform linear models, with gains concentrated in small and illiquid stocks and coming mostly from a few signals such as momentum, liquidity and volatility. At the daily horizon, Krauss, Do and Huck (2017) compare deep networks, gradient-boosted trees and random forests (Breiman, 2001) for S&P 500 constituents and report high raw returns that fall sharply after costs and in later years. Fischer and Krauss (2018) apply LSTM networks (Hochreiter & Schmidhuber, 1997) to the same problem and find an edge that also decays over time, which they attribute to markets becoming more efficient. Gradient-boosted trees such as LightGBM (Ke et al., 2017) have since become a common default for tabular financial data, while Transformer encoders (Vaswani et al., 2017) are increasingly used for sequences of prices and text.");
p("Two lessons from this literature shape the thesis. First, reported gains are largest where trading is most expensive and shrink after costs, so every result here is reported net of costs and for large caps, where the edge, if any, should be smallest. Second, deep models are not reliably better than tree ensembles on daily tabular features, so the thesis uses LightGBM as the main model and checks the conclusions with Random Forest, LSTM and Transformer models (Section 7.12).");

h2("2.2 Genetic programming for trading rules");
p("Genetic programming evolves computer programs by selection, crossover and mutation (Koza, 1992). Its main attraction for finance is that the result is a readable expression, for example 'hold the stock when the ADX is below twice the VIX', which a person can inspect and challenge. Strongly typed GP restricts the trees so that comparisons return Booleans and arithmetic stays numeric, which keeps every rule valid. Bloat, the growth of rules without gains in fitness, is controlled by depth limits, parsimony penalties and double-tournament selection. DEAP (Fortin et al., 2012) is a widely used Python framework, and GP has been applied successfully to complex decision problems such as game-playing strategies (Hauptman et al., 2012).");
p("The early trading literature is instructive. Neely, Weller and Dittmar (1997) evolve technical rules for foreign-exchange markets and find excess returns out of sample. Allen and Karjalainen (1999) apply the same idea to the S&P 500 index and find that, after transaction costs, the evolved rules do not beat buy-and-hold; their main value is that they tend to stay out of the market when volatility is high. That result is close to what this thesis finds two decades later for individual large caps. More recent work extends GP with richer representations, for example vectorial GP (Menoita & Silva, 2025), or with sentiment inputs (Christodoulaki & Kampouridis, 2023), but mostly evaluates on a single run without exposure-matched baselines.");

h2("2.3 Investor sentiment and attention");
p("Behavioural finance argues that investor mood and limited attention can move prices away from fundamentals. At the market level, Baker and Wurgler (2006) build a sentiment index from market-based proxies and show that high sentiment predicts low subsequent returns for hard-to-value stocks. The VIX, the option-implied expected volatility of the S&P 500, is widely interpreted as a measure of market fear (Whaley, 2000). The CNN Fear & Greed Index combines several such indicators, but its public history is short (Section 4.2).");
p("Text-based sentiment has a long history. Tetlock (2007) shows that a pessimistic tone in a Wall Street Journal column predicts falling prices followed by a reversal, which suggests a temporary sentiment effect rather than new information. Loughran and McDonald (2011) show that general-purpose word lists misclassify financial text and build a finance-specific dictionary. Lexicon methods such as VADER (Hutto & Gilbert, 2014) remain common for short social-media text, while FinBERT (Araci, 2019), a BERT model (Devlin et al., 2019) fine-tuned on financial text, is now a standard for news. Recent work moves from such encoder models toward large language models that reason about corporate and central-bank text (Li et al., 2023; Lopez-Lira & Tang, 2023; Singhal & Singhal, 2025).");
p("Social media and search data offer daily measures of investor attention. Bollen, Mao and Zeng (2011) report that a mood dimension extracted from Twitter improves the prediction of daily moves of the Dow Jones index. Da, Engelberg and Gao (2011) use Google search volume for ticker symbols as a direct measure of retail attention and find that rising attention predicts higher prices over the next two weeks and a reversal within the year. Preis, Moat and Stanley (2013) and Moat et al. (2013) report that changes in Google searches and in Wikipedia page views for finance-related terms precede market moves. These studies motivate the three attention and social-media sources used in this thesis: Google Trends, Wikipedia page views and tweets (Section 7.13). Most of them, however, test index-level effects, report in-sample or single-period results, and do not charge trading costs, which is why the thesis re-tests them under a stricter protocol.");

h2("2.4 Chart patterns");
p("Technical analysts use visual price patterns such as head-and-shoulders or cup-and-handle. Lo, Mamaysky and Wang (2000) formalize pattern recognition with kernel regression and find that several patterns carry some incremental information about the distribution of returns, although not necessarily exploitable profits. Practitioner sources describe the cup-and-handle as a rounded base followed by a shallow pullback and a breakout above the rim (Bulkowski, 2005). Pattern studies are especially exposed to look-ahead bias, because the shape of a pattern is easy to confirm with prices that come after the breakout. The event study in Section 7.8 shows exactly this effect in the original detector.");

h2("2.5 Backtest overfitting and evaluation");
p("A large methodological literature explains why many published trading results do not hold out of sample. Sullivan, Timmermann and White (1999) and White (2000) show that when many rules are tried on the same data, the best one looks significant by chance, and they propose bootstrap tests that account for this data snooping. Bailey et al. (2014) show that with enough backtests almost any strategy can be made to look profitable, and that the probability of backtest overfitting grows with the number of configurations tried. Harvey, Liu and Zhu (2016) argue that, given the number of factors already tested, a new factor should clear a much higher significance threshold than the usual 5% level. For machine learning on financial time series, López de Prado (2018) recommends walk-forward validation with purging and an embargo between training and test data, because overlapping labels otherwise leak future information into training.");
p("The evaluation design of the thesis follows this literature directly: an expanding walk-forward with a 21-day embargo, transaction costs, automated causality tests, repetition over several random seeds, paired tests across stocks with a Bonferroni correction where several comparisons are made, and placebo strategies that keep each strategy's exposure but destroy its timing (Sections 5.6-5.8). The placebo baselines address a weakness that is rarely tested in this literature: in a rising market, any long/flat strategy with high exposure earns a positive Sharpe ratio without any predictive skill.");

h2("2.6 Closest studies");
p("Six recent studies are closest to this work:");
bullets([
  "Christodoulaki & Kampouridis (2023) combine technical and sentiment analysis inside one GP tree, but use only basic news sentiment.",
  "Karadaş et al. (2025) combine textual and numerical modalities for multimodal stock price prediction, without rule-based interpretability.",
  "Sadek et al. (2025) model news-stock relations with a heterogeneous graph neural network: powerful but opaque.",
  "Menoita & Silva (2025) evolve trading strategies with vectorial GP, with a focus on technical volatility rather than sentiment-driven regimes.",
  "Mamillapalli et al. (2024) feed lexicon-based sentiment features into a GRU network.",
  "Talazadeh & Perakovic (2024) add sentiment features to a random forest.",
]);
p("Compared with these studies, the thesis uses a deliberately simple and interpretable model family, but evaluates it more strictly: every psychological source is tested by ablation, every result is compared with exposure-matched placebos and buy-and-hold net of costs, and positive findings are re-tested with a larger search and more seeds. Chapter 3 states the resulting contribution.");
// ============ 3. Contribution ============
h1("3. Contribution");
p("Compared with the studies reviewed in Chapter 2, we use a simpler model family but a stricter evaluation. GP acts as a readable gate on an ML prediction. Psychological factors are tested by ablation rather than assumed to help. Every result is reported net of costs against buy-and-hold and against placebo baselines, and negative results are reported in full.");

p("Specifically, the thesis contributes:");
bullets([
  "A strict evaluation protocol for hybrid ML-GP trading models: expanding walk-forward with an embargo, a per-fold coverage rule for late-starting features, transaction costs, automated causality tests and multi-seed repetition.",
  "Placebo baselines (circular timing shifts and exposure-matched random strategies) that separate timing skill from market exposure. They show that the ML classifier and the hybrid have no measurable timing skill in this setting.",
  "Ablations of every psychological source (VIX, behavioural statistics, FinBERT news sentiment, Google Trends, Wikipedia page views and tweets), repeated with a larger GP search and more seeds. They show that an apparent VIX effect in the reduced setting does not replicate, and that none of the sources gives a robust improvement.",
  "A documented audit of the implementation, including a decision-rule flaw, a placeholder-filling problem and a look-ahead error in the pattern detector, together with their effect on the results. In each case the corrected result is weaker than the uncorrected one.",
]);


// ============ 4. Data ============
h1("4. Data");
h2("4.1 Universe and period");
p("Ten large-cap U.S. stocks in three sectors: Technology (AAPL, MSFT, NVDA, GOOGL), Energy (XOM, CVX, COP) and Healthcare (JNJ, PFE, UNH). Market benchmarks: SPY, XLK, XLE, XLV. Daily adjusted prices were downloaded from Yahoo Finance for 02.01.2013 to 29.12.2023, giving 2,768 trading days per instrument. The stocks are present-day large caps, which introduces survivorship bias (Section 8.4).");
h2("4.2 Psychological and sentiment indicators");
bullets([
  "VIX level, daily change and a rolling z-score (available over the whole period).",
  "CNN Fear & Greed Index, available only from 01.02.2021 (734 trading days, 26.5% of the period).",
  "Behavioural statistics computed from each stock's own returns over 21- and 63-day windows: skewness, kurtosis, maximum drawdown and the share of up-volume.",
]);
caption("Table 4.1. Psychological and sentiment signals in the dataset.");
table(["Signal", "Scope", "First date", "Last date", "Observations"], [2200, 1800, 1700, 1600, 1700], [
  ["VIX level", "Market-wide", "02.01.2013", "29.12.2023", "2,768"],
  ["VIX daily change", "Market-wide", "03.01.2013", "29.12.2023", "2,767"],
  ["VIX rolling z-score", "Market-wide", "31.12.2013", "29.12.2023", "2,517"],
  ["CNN Fear & Greed", "Market-wide", "01.02.2021", "29.12.2023", "734"],
  ["Skewness, kurtosis (21d, 63d)", "Per stock", "Feb-Apr 2013", "29.12.2023", "about 27,000 each (10 stocks)"],
  ["Max drawdown, up-volume share (21d, 63d)", "Per stock", "Jan-Apr 2013", "29.12.2023", "about 27,000 each (10 stocks)"],
]);
p("Further sources. Investor attention is measured by weekly Google Trends search interest (2013-2023) and daily Wikipedia page views of each company (from July 2015). Social-media sentiment comes from a public research dataset of about 2.5 million tweets on AAPL, MSFT and GOOGL (2015-2019), scored with VADER. News sentiment comes from 62,572 unique headlines on the ten stocks in the FNSPID corpus (Dong et al., 2024), scored with FinBERT; their coverage is uneven across stocks and years. Reddit data at the required depth and a put/call ratio series were not available, and LLM-based reasoning over text was not run. These sources and their limits are described with the experiments that use them (Sections 7.11 and 7.13) and in Section 8.4.");
h2("4.3 Features and labels");
p("Each stock has 126 candidate features per day: technical indicators (RSI, MACD, ATR, SMA/EMA distances, Bollinger bands, ADX and directional index), returns and return statistics over 5, 10 and 21 days, relative volume, lagged values (1, 2, 3 and 5 days) and the psychological indicators with their lags. All features use only information available at the close of day t; this is checked by automated tests (Section 5.6).");
p("The label is the direction of the forward return over h trading days: Up if the return exceeds a volatility-scaled threshold θ_t = 0.5 · σ_t · √h, Down if it is below −θ_t, and Neutral otherwise. Here σ_t is the trailing 63-day standard deviation of daily returns, so the threshold itself is causal. The main experiments use h = 5 days, and Section 7.6 adds h = 1 and h = 21. For the regression head the target is the h-day forward return itself.");
caption("Table 4.2. Stocks and class distribution of the 5-day label (share of days, whole sample).");
table(["Stock", "Sector", "Trading days", "Down", "Neutral", "Up"], [1300, 2000, 1400, 1400, 1400, 1500], [
  ["AAPL", "Technology", "2,768", "24%", "40%", "37%"], ["MSFT", "Technology", "2,768", "21%", "43%", "36%"],
  ["NVDA", "Technology", "2,768", "23%", "41%", "36%"], ["GOOGL", "Technology", "2,768", "24%", "42%", "34%"],
  ["XOM", "Energy", "2,768", "26%", "42%", "31%"], ["CVX", "Energy", "2,768", "26%", "42%", "32%"],
  ["COP", "Energy", "2,768", "27%", "41%", "32%"], ["JNJ", "Healthcare", "2,768", "25%", "42%", "33%"],
  ["PFE", "Healthcare", "2,768", "26%", "43%", "31%"], ["UNH", "Healthcare", "2,768", "23%", "43%", "34%"],
]);
p("The classes are not balanced. Neutral is the largest class (40-43%), and Up covers only about a third of days. This matters for how a three-class prediction is turned into a trade (Section 5.3).");

// ============ 4. Methodology ============
h1("5. Methodology");
h2("5.1 Pipeline");
p("The pipeline has seven stages: data acquisition and calendar alignment; feature engineering; labelling; ML training per walk-forward fold; GP rule evolution per fold; combination into the hybrid; and a cost-aware backtest. Every learned component sees only the training data of its own fold. Figure 5.1 shows the architecture.");
B.push({ type: "image", file: "figs_final/fig_arch.png", w: 450, h: 220, caption: "Figure 5.1. System architecture and data flow (yellow boxes: extensions evaluated as separate experiments)." });
h2("5.2 ML model");
p("The ML model is a LightGBM classifier with three classes (Down, Neutral, Up). The settings are deliberately conservative because the signal is weak: 300 trees, learning rate 0.03, 31 leaves, at least 30 samples per leaf, row and column subsampling of 0.8, L2 regularization 1.0 and balanced class weights. The settings were fixed in advance and not tuned on the test periods. For the regression head (Section 7.6) a LightGBM regressor with the same tree settings predicts the h-day forward return.");
h2("5.3 Decision rule");
p("A three-class prediction has to be turned into a long/flat position. The original implementation went long when P(Up) > 0.5. Because Up covers only about a third of days, this threshold is rarely met, and the model was invested on only about a quarter of days. We therefore also evaluate the rule P(Up) > P(Down): long when the model considers a rise more likely than a fall. This rule was introduced after the exposure problem was diagnosed, so it is a motivated but post-hoc change. Both rules are reported in the main comparison, and the corrected rule is used in all later experiments, where it was fixed in advance.");
h2("5.4 Genetic programming");
p("GP evolves one Boolean rule per walk-forward fold with strongly typed DEAP trees. Terminals are a curated set of up to 16 interpretable, z-scored features: RSI, MACD histogram and difference, ATR%, distances to SMA-50 and EMA-20, Bollinger %B, ADX, directional-index difference, one-day return, relative volume, VIX level and z-score, Fear & Greed, 21-day drawdown and skewness, plus random constants. The z-scoring uses training statistics only. Functions are +, −, ×, protected division, comparisons (<, >) and Boolean and/or/not.");
p("Fitness is the in-sample Sharpe ratio of the rule's long/flat strategy net of costs, minus a parsimony penalty of 0.001 per node. Bloat is controlled by a depth cap of 6 and double-tournament selection (tournament size 7). Crossover and mutation probabilities are 0.8 and 0.15. The proposal's full setting is a population of 400 for 60 generations. For computational reasons we used a reduced setting (60 × 15) for the main three-seed experiments, and a larger setting (200 × 30, five seeds) to check how the results change with more search (Section 7.2).");
h2("5.5 Hybrid");
p("The hybrid works in filter mode: it holds the stock only when the ML model is long and the GP rule is also long. The GP rule acts as a readable veto on the ML signal. The ensemble and stacking modes mentioned in the proposal were not implemented; the code raises an error if they are selected, so they cannot be used by mistake.");
h2("5.6 Validation protocol");
p("We use an expanding-window walk-forward. Each fold trains on all earlier data (at least 756 trading days, about three years), skips an embargo of 21 trading days, which is at least as long as the longest label horizon so that no training label overlaps the test period, and tests on the next block. Test blocks do not overlap, so every out-of-sample date is predicted once by a model that never saw it. With 252-day test blocks the out-of-sample period runs from May 2016 to December 2023.");
p("A feature observed on fewer than half of the training days of a fold is excluded from that fold, for both ML and GP. Without this rule, a late-starting series such as Fear & Greed would be a constant placeholder during training but take real values during testing. Because training starts in 2013, Fear & Greed never meets the threshold, so it plays no role in the reported results.");
p("Automated tests (38 in total, all passing) check, among other things, that every feature computed from history truncated at day t equals its full-history value. A positive control confirms that the labels do look ahead, so the test can actually detect leakage. A separate test checks that every cup-and-handle event is still detected when the price series ends on the event day.");
h2("5.7 Backtest and metrics");
p("A signal decided at the close of day t is held from day t+1, so trades are effectively filled at the close that produced the signal. This is optimistic, so a two-day lag is reported as a sensitivity check. Costs of 5 basis points commission plus 5 basis points slippage are charged on every unit of turnover. Metrics are the annualized Sharpe and Sortino ratios (252 days, no interest on cash), maximum drawdown, CAGR, time in market, per-regime Sharpe, Sharpe on high-fear (VIX at or above its 80th percentile) and calm days, the information ratio against buy-and-hold, and a complexity-adjusted return (information ratio divided by average GP tree depth). For the classifier we report the AUC for Up versus not-Up and accuracy against the majority-class share. For the regressor we report RMSE, MAE and the information coefficient (correlation of forecast and outcome).");
h2("5.8 Statistical testing");
p("Each configuration is repeated with several seeds, which change both the LightGBM seed and the GP evolution. Strategies are compared per stock, averaging over seeds, with a paired bootstrap of the mean difference (95% interval) and a two-sided Wilcoxon signed-rank test over the ten stocks. The stocks are correlated and share market-wide inputs, so these tests are indicative rather than exact. Where several comparisons are made, we state whether a result survives a Bonferroni correction.");
p("Placebo baselines. A long/flat strategy can have a positive Sharpe ratio simply because it holds a rising stock, without any timing skill. Two placebo baselines separate these effects. (a) Timing shift: the position series is shifted circularly by a random number of days (at least 21) against the returns, 200 times per stock and seed. This keeps the time in market and turnover but destroys the timing. (b) Matched random: 200 random long/flat series with the same mean holding periods in and out of the market, hence about the same exposure and turnover. We report the percentile of the actual Sharpe ratio among its placebos, where 0.5 means chance level, and test the per-stock percentiles against 0.5 with a one-sided Wilcoxon test.");

module.exports = { blocks: B };
