// Static (result-independent) content of the interim report, as typed blocks.
// Block types: h1, h2, p, bullets, table {cols, rows, widths}, pagebreak
const B = [];
const h1 = (t) => B.push({ type: "h1", text: t });
const h2 = (t) => B.push({ type: "h2", text: t });
const p = (t) => B.push({ type: "p", text: t });
const bullets = (items) => B.push({ type: "bullets", items });

// ---------------- I. Updates from the proposal ----------------
h1("I. Updates from the Proposal");
p("This report extends the final project proposal signed on 10.01.2026. As required, the table below summarizes every change relative to the original proposal; the remaining sections restate the proposal in updated form and add the results. Section VII first reports the preliminary experiments (reduced configuration) and then, in Section VII.11, the experiments completed afterwards: a larger GP configuration, news, search and social-media sentiment, further horizons, model families, tuning and clustering.");
B.push({
  type: "table",
  widths: [1400, 2300, 3200, 2100],
  cols: ["Area", "Original proposal", "Update", "Reason"],
  rows: [
    ["Social-media data", "Sentiment from Twitter/X and Reddit over at least 10 years.",
     "Twitter: about 2.5 million tweets on AAPL, MSFT and GOOGL (2015-2019, a public research dataset), scored with VADER. News: 62,572 FNSPID headlines on the ten stocks, scored with FinBERT. Reddit was not used (Section VII.11).",
     "No free social-media history covers all stocks over ten years; the public tweet dataset covers three of the stocks."],
    ["Fear & Greed coverage", "CNN Fear & Greed Index over the study period.",
     "The public endpoint serves data only from February 2021 (734 of 2,768 trading days, 26.5%). A feature is now used in a fold only if at least half of its training days are observed. Because training data start in 2013, the index never reaches this threshold, so the results in this report contain no Fear & Greed information. (The original implementation filled the missing values with a placeholder, so rules could use the index in a way that was never tested on real values; this was corrected during the review.)",
     "Data availability."],
    ["Validation protocol", "Time-series-aware train/validation/test splits.",
     "Expanding-window walk-forward with a 21-day embargo, one-day signal lag (decided at the close of day t, held from t+1), and costs (5 bps commission + 5 bps slippage per unit of turnover). 38 automated tests, including no-lookahead tests (all pass).",
     "Strengthens the reliability of every reported result."],
    ["ML models", "Gradient Boosting, Random Forest, LSTM, Transformer.",
     "LightGBM (primary model), Optuna-tuned LightGBM, Random Forest, LSTM and Transformer are all evaluated under the same folds (Section VII.11).",
     "Tree ensembles are strong on tabular financial features and run on a laptop."],
    ["Genetic Programming", "Evolve interpretable rules optimized for return and simplicity.",
     "Strongly typed GP (DEAP). Fitness = in-sample Sharpe net of costs minus a parsimony penalty; depth cap of 6; a new rule is evolved on every walk-forward fold using training data only.",
     "Concrete, defensible instantiation of the proposal."],
    ["Hybrid integration", "GP outputs as constraints or filters on ML predictions.",
     "Filter mode is the main hybrid (ML long only when the GP rule also signals long). A union (either long) and a soft vote were evaluated as alternatives. Stacking is not implemented; the code now raises an error instead of silently falling back.",
     "Filter mode is the most interpretable."],
    ["Evaluation", "Directional metrics, Sharpe, Sortino, drawdown, RMSE/MAE, interpretability, sentiment-weighted profitability, complexity-adjusted return, ablation.",
     "Implemented: Sharpe, Sortino, max drawdown, hit rate, per-regime Sharpe, information ratio, complexity-adjusted return, VIX-conditioned Sharpe, cup-and-handle event study (a look-ahead error in the detector was found and fixed). Added: multi-seed runs, paired bootstrap tests, placebo tests, and an ablation with and without psychological features (reduced configuration). Also done: RMSE/MAE with a regression head, the ablation repeated with a larger GP configuration and five seeds, and a dynamic ten-stock portfolio (Section VII.11).",
     "Answers the research questions directly and quantifies uncertainty."],
    ["Decision rule", "Not specified in the proposal.",
     "The original implementation trades the ML model only when P(Up) > 0.5, which left it in the market on about 27% of days because the 'Up' class covers roughly a third of days. A corrected rule, P(Up) > P(Down), is evaluated alongside; both are reported.",
     "Exposure diagnosis during review of the implementation."],
    ["Prediction horizons","1-day, 1-week, 1-month.",
     "1-, 5- and 21-day horizons evaluated, as classifier and as regressor.",
     "-"],
    ["Further items", "LLM-based text analysis, stock clustering, dynamic portfolio management, Optuna tuning, Google Trends, event data.",
     "Done: stock clustering, dynamic portfolio, Optuna tuning, Google Trends and Wikipedia page views (Section VII.11). Not done: LLM-based reasoning over text and event data.",
     "Time and data availability."],
    ["Work plan", "14 weeks in 6 phases.",
     "Revised timeline (Section VIII). The project is behind the original schedule.",
     "Delays in the first phases."],
  ],
});

// ---------------- II. Motivation ----------------
h1("II. Motivation");
p("Stock markets are shaped by economic conditions, corporate performance and, importantly, investor psychology. Fear, greed, overconfidence and herd behaviour can move prices away from what fundamentals alone would suggest. Machine-learning (ML) models capture non-linear numerical patterns well, but they are usually black boxes, and they rarely account for sentiment. Genetic Programming (GP), by contrast, evolves compact, human-readable trading rules, which are attractive when decisions must be explained.");
p("This project studies a white-box hybrid: an ML model that predicts the direction of a stock, filtered by a GP-evolved rule that a human can read, enriched with psychological indicators. The aim is not to claim that the market can be beaten, but to measure carefully, net of trading costs and without look-ahead bias, what each component adds.");

// ---------------- III. Literature ----------------
h1("III. Literature Review");
p("Classical statistical forecasters such as ARIMA and linear regression give baselines but struggle with non-linear market dynamics. Ensemble methods (Random Forest, Gradient Boosting) and deep sequence models (LSTM, Transformer) improve on them, yet they are often criticized for opacity. GP has been used to evolve readable decision rules and trading strategies that adapt to changing conditions (Hauptman et al., 2012).");
p("Behavioural finance links sentiment from news, analyst reports, social media and search activity to short-term price moves. FinBERT and VADER are widely used to score text, and aggregate measures such as the CNN Fear & Greed Index and the VIX summarize mood at the market level. Recent surveys describe a shift from encoder models such as BERT toward generative large language models (LLMs), which are reported to extract more complex sentiment and to reason about corporate and central-bank text (Li et al., 2023; Lopez-Lira & Tang, 2023; Singhal & Singhal, 2025).");
p("Five recent studies are closest to this work, and we position the project against them:");
bullets([
  "Christodoulaki & Kampouridis (2023) combine technical and sentiment analysis inside one GP tree, but use only basic news sentiment.",
  "Karadaş et al. (2025) combine textual and numerical modalities for multimodal stock price prediction, without the interpretability of rule-based components.",
  "Sadek et al. (2025) model news-stock relations with a heterogeneous graph neural network: powerful but opaque.",
  "Menoita & Silva (2025) evolve trading strategies with vectorial GP, focusing on technical volatility rather than sentiment-driven regimes.",
  "Mamillapalli et al. (2024) feed lexicon-based sentiment features into a GRU network for stock prediction.",
]);
p("Contribution of this project. We evaluate a hybrid in which GP provides a readable gate on an ML prediction, together with market-implied psychological factors, under a strict evaluation protocol (walk-forward with embargo, transaction costs, automated no-lookahead tests, multi-seed repetition). We also report where the approach fails, including when it does not beat buy-and-hold.");

// ---------------- IV. Research problem ----------------
h1("IV. Research Problem and Objectives");
p("Research question. Can a hybrid ML-GP model, using historical financial data and sentiment-based psychological indicators, outperform traditional ML-only approaches in predicting short- and medium-term stock-market trends, while remaining interpretable for practical trading? Furthermore, can specific stock behaviour patterns be identified and statistically tested, for example the predictive value of the cup-and-handle pattern?");
p("Objectives:");
bullets([
  "Develop a hybrid framework integrating ML models with GP for short- and medium-term trend forecasting.",
  "Integrate text-based sentiment: FinBERT on news headlines and VADER on tweets (LLM-based reasoning left for future work).",
  "Compare predictive performance and interpretability of the hybrid with ML-only baselines and test the significance of psychological indicators.",
  "Design interpretable trading rules with GP.",
  "Test robustness across market regimes (bull, bear, sideways) and across groups of stocks, including clustering.",
]);
p("Inputs: OHLCV prices, volatility and technical indicators, psychological indicators, static attributes (sector). Outputs: probabilistic Up/Down/Neutral trend predictions and interpretable GP trading rules.");

// ---------------- V. Data ----------------
h1("V. Data Description");
p("Universe. Ten large-cap U.S. stocks in three sectors: Technology (AAPL, MSFT, NVDA, GOOGL), Energy (XOM, CVX, COP) and Healthcare (JNJ, PFE, UNH). Market benchmarks: SPY, XLK, XLE, XLV. Daily prices were downloaded from Yahoo Finance for 02.01.2013 to 29.12.2023 (2,768 trading days per instrument).");
p("Psychological and sentiment indicators currently in use:");
bullets([
  "VIX level, daily change and a rolling z-score (available over the whole period).",
  "CNN Fear & Greed Index, available only from 01.02.2021 (734 trading days).",
  "Behavioural statistics computed from each stock's own returns over 21- and 63-day windows: skewness, kurtosis, maximum drawdown and the share of up-volume.",
]);
B.push({ type: "caption", text: "Table 1. Psychological and sentiment signals currently in the dataset." });
B.push({
  type: "table", widths: [2200, 1800, 1700, 1600, 1700],
  cols: ["Signal", "Scope", "First date", "Last date", "Observations"],
  rows: [
    ["VIX level", "Market-wide", "02.01.2013", "29.12.2023", "2,768"],
    ["VIX daily change", "Market-wide", "03.01.2013", "29.12.2023", "2,767"],
    ["VIX rolling z-score", "Market-wide", "31.12.2013", "29.12.2023", "2,517"],
    ["CNN Fear & Greed", "Market-wide", "01.02.2021", "29.12.2023", "734"],
    ["Skewness, kurtosis (21d, 63d)", "Per stock", "Feb-Apr 2013", "29.12.2023", "about 27,000 each (10 stocks)"],
    ["Max drawdown, up-volume share (21d, 63d)", "Per stock", "Jan-Apr 2013", "29.12.2023", "about 27,000 each (10 stocks)"],
  ],
});
p("A put/call ratio loader exists but the data file was not available, so this indicator is not used. Google Trends, Wikipedia page views, FinBERT news sentiment and VADER tweet sentiment were added after the preliminary run; they are described with their results in Section VII.11 and in the final thesis.");
p("Features and labels. Each stock has 126 features per day: technical indicators (RSI, MACD, ATR, SMA/EMA, Bollinger bands, ADX), lagged values (1, 2, 3, 5 days), rolling statistics (5, 10, 21 days) and the psychological indicators. All features use only information available up to day t. The label is the direction of the forward return over a 5-day (short) or 21-day (medium) horizon: Up if the return exceeds a volatility-scaled threshold (0.5 times the trailing 63-day standard deviation), Down if it is below the negative threshold, Neutral otherwise. For the 5-day horizon the classes are roughly 21-27% Down, 40-43% Neutral and 31-37% Up across the ten stocks.");

B.push({ type: "caption", text: "Table 2. Stocks and class distribution of the 5-day directional label (share of days, whole sample)." });
B.push({
  type: "table", widths: [1300, 2000, 1400, 1400, 1400, 1500],
  cols: ["Stock", "Sector", "Trading days", "Down", "Neutral", "Up"],
  rows: [
    ["AAPL", "Technology", "2,768", "24%", "40%", "37%"], ["MSFT", "Technology", "2,768", "21%", "43%", "36%"],
    ["NVDA", "Technology", "2,768", "23%", "41%", "36%"], ["GOOGL", "Technology", "2,768", "24%", "42%", "34%"],
    ["XOM", "Energy", "2,768", "26%", "42%", "31%"], ["CVX", "Energy", "2,768", "26%", "42%", "32%"],
    ["COP", "Energy", "2,768", "27%", "41%", "32%"], ["JNJ", "Healthcare", "2,768", "25%", "42%", "33%"],
    ["PFE", "Healthcare", "2,768", "26%", "43%", "31%"], ["UNH", "Healthcare", "2,768", "23%", "43%", "34%"],
  ],
});
p("The label classes are not balanced: Neutral is the largest class (40-43%) and the Up class covers only about a third of days, which matters for how a three-class model is turned into a trading decision (Section VII.1).");

// ---------------- VI. Methodology ----------------
h1("VI. Methodology");
h2("VI.1 Pipeline");
p("Data acquisition and alignment, feature engineering, labelling, model training per walk-forward fold, GP rule evolution per fold, hybrid combination, and a cost-aware backtest. Every component sees only training data of its own fold. Figure 1 shows the architecture; yellow boxes are extensions that were evaluated as separate experiments (Section VII.11).");
B.push({ type: "image", file: "../figs_final/fig_arch.png", w: 450, h: 220, caption: "Figure 1. System architecture and data flow (yellow boxes: extensions evaluated in Section VII.11)." });
h2("VI.2 Models");
bullets([
  "ML: LightGBM (300 trees, learning rate 0.03, 31 leaves, subsample 0.8, column sampling 0.8, L2 regularization 1.0), deliberately conservative because the financial signal is weak. The original implementation goes long if P(Up) > 0.5 and is otherwise flat; we additionally evaluate a corrected rule, long if P(Up) > P(Down) (Section VII.1).",
  "GP: strongly typed genetic programming (DEAP) over a curated set of up to 16 interpretable terminals (those passing the coverage rule of Section VI.3) (e.g. RSI, MACD histogram, ATR%, distance to SMA-50, ADX, VIX z-score). Fitness is the in-sample Sharpe ratio of the implied long/flat strategy, net of costs, minus a parsimony penalty (0.001 per node). Bloat is controlled by a depth cap of 6 and double-tournament selection.",
  "Hybrid (filter mode): take the ML long position only when the GP rule also signals long.",
  "Baselines: buy-and-hold on the same out-of-sample window.",
]);
h2("VI.3 Validation and backtesting");
p("Expanding-window walk-forward: train on all earlier data (at least about 3 trading years), skip an embargo of 21 trading days (at least the longest label horizon), and test on the next block; blocks do not overlap, so every date is predicted once by a model that never saw it. A signal decided at the close of day t is held from day t+1, so trades are effectively filled at the close that produced the signal; a two-day lag is evaluated as a sensitivity check. Costs of 5 bps commission and 5 bps slippage are charged on every unit of turnover. Strategies are long/flat. Metrics: annualized Sharpe and Sortino ratios (252 days), maximum drawdown, hit rate, and per-regime Sharpe (regimes labelled from SPY).");
p("No-lookahead guarantee. Automated tests recompute each feature from history truncated at day t and check that it equals the full-history value; a positive control confirms that labels do look ahead, so the test can actually detect leakage. Scalers are fit on training slices only. A feature observed on fewer than half of the training days of a fold is excluded from that fold for both the ML model and GP; otherwise a series that starts late would be a constant placeholder during training but take real values in testing. The cup-and-handle detector has its own causality test (Section VII.8).");
h2("VI.4 Run configuration used for the results below");
p("To keep the repeated runs tractable on a laptop, the experiments in this report use a coarser protocol than the project's full configuration: test blocks of 252 days (about one year) instead of 126, and a small GP (population 60, 15 generations) instead of the full setting (population 400, 60 generations). A larger configuration (population 200, 30 generations, five seeds) was run afterwards; its results are summarized in Section VII.11.");

module.exports = { blocks: B };
