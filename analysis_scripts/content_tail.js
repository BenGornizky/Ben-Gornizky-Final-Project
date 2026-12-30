const B = [];
const h1 = (t) => B.push({ type: "h1", text: t });
const p = (t) => B.push({ type: "p", text: t });

h1("VIII. Work Plan (Updated)");
p("The project ran behind the original 14-week plan, but all experimental phases are now complete. The table below lists the status of each phase; the remaining work is the final report and presentation, whose date is to be confirmed with the project office.");
B.push({
  type: "table", widths: [2300, 3300, 1500, 1900],
  cols: ["Phase", "Status / remaining tasks", "Target", "Deliverable"],
  rows: [
    ["1. Data acquisition and preprocessing", "Done: prices, VIX, behavioural statistics, Fear & Greed (from 2021), FNSPID news, Google Trends, Wikipedia page views, tweets for three stocks.", "Done", "Aligned dataset with textual sentiment"],
    ["2. Feature engineering", "Done: 126 technical and psychological features per stock, plus causal FinBERT, VADER, search and page-view features (verified by rebuilding from truncated data).", "Done", "Final feature set"],
    ["3. Model development", "Done: LightGBM, Random Forest, LSTM, Transformer, GP, hybrid filter, union and soft vote, pooled cluster models, 1-, 5- and 21-day horizons. Stacking not implemented.", "Done", "Prototype of all model variants"],
    ["4. Training and optimization", "Done: Optuna tuning, larger GP configuration (population 200, 30 generations, five seeds), RMSE/MAE regression head. Not done: the full GP configuration (400 x 60) and 126-day test blocks, for computational reasons.", "Done", "Tuned models with validated performance"],
    ["5. Evaluation and backtesting", "Done: multi-seed comparison, significance and placebo tests, ablations, cup-and-handle event study, per-regime and fear-conditioned analysis, complexity-adjusted return, dynamic portfolio (Section VII).", "Done", "Performance report with figures"],
    ["6. Final report and presentation", "Draft thesis, defense presentation and poster prepared; final revision pending.", "To be confirmed", "Final thesis and slides"],
  ],
});

h1("IX. References");
const refs = [
  "Christodoulaki, E., & Kampouridis, M. (2023). Combining technical and sentiment analysis under a genetic programming algorithm. In Advances in Intelligent Systems and Computing (Vol. 1454, pp. 532-545). Springer. https://doi.org/10.1007/978-3-031-55568-8_42",
  "Talazadeh, S., & Perakovic, D. (2024). SARF: Enhancing stock market prediction with sentiment-augmented random forest. arXiv preprint. https://arxiv.org/abs/2410.07143",
  "Mamillapalli, A., Ogunleye, B., Timoteo Inacio, S., & Shobayo, O. (2024). GRUvader: Sentiment-informed stock market prediction. Mathematics, 12(23), 3801. https://arxiv.org/abs/2412.06836",
  "Devlin, J., Chang, M. W., Lee, K., & Toutanova, K. (2019). BERT: Pre-training of deep bidirectional transformers for language understanding. Proceedings of NAACL-HLT 2019, 4171-4186.",
  "Hutto, C., & Gilbert, E. (2014). VADER: A parsimonious rule-based model for sentiment analysis of social media text. Proceedings of ICWSM, 216-225.",
  "Hauptman, A., Elyasaf, A., & Sipper, M. (2012). Evolutionary design of FreeCell solvers. IEEE Transactions on Computational Intelligence and AI in Games, 4(4), 270-283.",
  "Karadas, F., Eravci, B., & Ozbayoglu, A. M. (2025). Multimodal stock price prediction. Proceedings of the 17th International Conference on Agents and Artificial Intelligence (ICAART 2025), Vol. 3, 687-694. https://arxiv.org/abs/2502.05186",
  "Sadek, N., Moawad, M., Naguib, C., & Elzahaby, M. (2025). A hybrid model for stock market forecasting: Integrating news sentiment and time series data with graph neural networks. Proceedings of the 5th International Conference on AI Research (ICAIR 2025), 452-462. https://arxiv.org/abs/2512.08567",
  "Menoita, R., & Silva, S. (2025). Evolving financial trading strategies with vectorial genetic programming. arXiv:2504.05418.",
  "Kong, X., et al. (2025). EL-MTSA: Stock prediction model based on ensemble learning and multimodal time series analysis. Applied Sciences. https://www.mdpi.com/2076-3417/15/9/4669",
  "Li, Y., Wang, S., Ding, H., & Chen, H. (2023). Large language models in finance: A survey. Proceedings of the 4th ACM International Conference on AI in Finance. arXiv:2311.10723.",
  "Lopez-Lira, A., & Tang, Y. (2023). Can ChatGPT forecast stock price movements? Return predictability and large language models. SSRN.",
  "Singhal, A., & Singhal, N. (2025). Analogy-driven financial chain-of-thought (AD-FCoT): A prompting approach for financial sentiment analysis. arXiv:2509.12611.",
  "Fortin, F.-A., De Rainville, F.-M., Gardner, M.-A., Parizeau, M., & Gagne, C. (2012). DEAP: Evolutionary algorithms made easy. Journal of Machine Learning Research, 13, 2171-2175.",
  "Araci, D. (2019). FinBERT: Financial sentiment analysis with pre-trained language models. arXiv:1908.10063.",
  "Dong, Z., Fan, X., & Peng, Z. (2024). FNSPID: A comprehensive financial news dataset in time series. Proceedings of KDD 2024. arXiv:2402.06698.",
  "Akiba, T., Sano, S., Yanase, T., Ohta, T., & Koyama, M. (2019). Optuna: A next-generation hyperparameter optimization framework. Proceedings of KDD 2019, 2623-2631.",
  "Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. Neural Computation, 9(8), 1735-1780.",
  "Vaswani, A., et al. (2017). Attention is all you need. Advances in Neural Information Processing Systems 30.",
  "Ke, G., et al. (2017). LightGBM: A highly efficient gradient boosting decision tree. Advances in Neural Information Processing Systems 30.",
  "Yahoo Finance. Historical market data. https://finance.yahoo.com ; CNN Business. Fear & Greed Index. https://money.cnn.com/data/fear-and-greed",
];
refs.forEach((r, i) => p(`[${i + 1}] ${r}`));

module.exports = { blocks: B };
