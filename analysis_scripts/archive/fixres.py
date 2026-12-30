s=open('content_results.js',encoding='utf8').read()
def sb(a,b):
    global s
    assert a in s,a[:50]; s=s.replace(a,b)
sb('  h2("VII.6 Interpretation");','''  h2("VII.6 Is there any timing skill? Placebo test");
  p("Sharpe ratios of long/flat strategies mix two things: skill in choosing when to hold, and mere exposure to a rising market. To separate them, each strategy's position series was circularly shifted by a random number of days (at least 21) against the return series, 200 times per stock and seed. This keeps the time in market and the turnover unchanged but destroys any timing information. Across 30 stock-seed runs per strategy:");
  B.push({ type: "caption", text: "Table 6. Actual versus placebo Sharpe ratio (circular-shift timing test, mean over 10 stocks and 3 seeds)." });
  B.push({
    type: "table", widths: [3000, 1700, 2100, 2400],
    cols: ["Strategy", "Actual Sharpe", "Placebo Sharpe (mean)", "Mean percentile of actual"],
    rows: [["ML, corrected rule", "0.39", "0.41", "0.48"], ["GP only", "0.47", "0.42", "0.57"], ["Hybrid, corrected rule", "0.28", "0.26", "0.53"]],
  });
  p("In no case does the actual strategy rank meaningfully above its shifted versions (a percentile of 0.50 means no better than chance). As a second check, the correlation between the ML score P(Up) - P(Down) and the subsequent five-day return is 0.001 on average, and the three-class accuracy of the ML model is 37.4%, below the share of the most frequent class (neutral, about 40-43%). The Sharpe ratios in Table 3 therefore reflect exposure to a market that rose during the test period, not demonstrated predictive ability. This is the central finding of the preliminary results.");

  h2("VII.7 Interpretation");''')
sb('h2("VII.7 Limitations','h2("VII.8 Limitations')
sb('We therefore claim only that the interpretable GP rules were competitive with the black-box ML model in this setting, not that they were better.','Given the placebo results of Section VII.6, we make no claim that either approach is better, only that neither shows evidence of skill.')
sb('Part of the original ML shortfall against buy-and-hold was therefore an exposure effect rather than poor prediction.','The original ML shortfall against buy-and-hold was therefore largely an exposure effect, and the corrected rule does not change the conclusion of Section VII.6.')
sb('The results are not sensitive to the execution assumption. A two-day lag','The ranking is not sensitive to the execution assumption, although this assumption is optimistic (fills at the close that generated the signal). A two-day lag')
sb('Fear & Greed data cover only about a quarter of the period,','Fear & Greed data cover only about a quarter of the period and, in the implementation reviewed, missing values are filled with a neutral placeholder in earlier folds (to be corrected before any ablation); results were also found not to be exactly reproducible for the GP component when the same seed is rerun (under investigation);')
open('content_results.js','w',encoding='utf8').write(s)
print('ok')
