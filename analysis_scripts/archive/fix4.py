def edit(fn, pairs):
    s = open(fn, encoding='utf8').read()
    for a, b in pairs:
        assert a in s, (fn, a[:60]); s = s.replace(a, b)
    open(fn, 'w', encoding='utf8').write(s)

edit('content_static.js', [
 ('In earlier folds the indicator is unavailable; in the evaluated implementation its missing values are filled with a neutral placeholder rather than excluded, so conclusions about its contribution are not yet reliable (to be corrected).',
  'A feature is now used in a fold only if at least half of its training days are observed. Because training data start in 2013, the index never reaches this threshold, so the results in this report contain no Fear & Greed information. (The original implementation filled the missing values with a placeholder, so rules could use the index in a way that was never tested on real values; this was corrected during the review.)'),
 ('35 automated tests, including no-lookahead tests (34 pass, 1 skipped in the current environment).',
  '37 automated tests, including no-lookahead tests (36 pass, 1 skipped in the current environment).'),
 ('Scalers are fit on training slices only.',
  'Scalers are fit on training slices only. A feature observed on fewer than half of the training days of a fold is excluded from that fold for both the ML model and GP; otherwise a series that starts late would be a constant placeholder during training but take real values in testing.'),
 ('over a curated set of 16 interpretable terminals', 'over a curated set of up to 16 interpretable terminals (those passing the coverage rule of Section VI.3)'),
])
edit('content_results.js', [
 ('(for example, an expression subtracted from itself in the AAPL rule, which reduces it to a single comparison)',
  '(for example, the XOM rule adds the VIX to itself, which is just a doubled threshold, and in other folds an expression is subtracted from itself)'),
 ('Against the corrected ML model the difference shrinks to ${tl(t(GP, ML1))} and is not distinguishable from zero (p = ${tp(t(GP, ML1))}). Given the placebo results of Section VII.6, we make no claim that either approach is better, only that neither shows evidence of skill.',
  'Against the corrected ML model the difference is ${tl(t(GP, ML1))} (bootstrap interval ${f2(t(GP, ML1).ci95[0])} to ${f2(t(GP, ML1).ci95[1])}, Wilcoxon p = ${tp(t(GP, ML1))}, better on ${t(GP, ML1).a_better} of ${t(GP, ML1).n} stocks): borderline at best with ten correlated stocks. Since the placebo tests of Section VII.6 find no timing skill for either approach, the difference more likely reflects how much and when each strategy is exposed to the market than better prediction, and we make no claim that GP is the better predictor.'),
 ('Fear & Greed data cover only about a quarter of the period and, in the implementation reviewed, missing values are filled with a neutral placeholder in earlier folds (to be corrected before any ablation);',
  'Fear & Greed data cover only about a quarter of the period and are excluded by the coverage rule, so the psychological factors tested here are the VIX-based and behavioural indicators only; the results differ slightly from an earlier run of this study made before the coverage rule was introduced (for example, GP Sharpe 0.47 then versus ' + "${f2(L1[GP].sharpe)}" + ' now), which shows how sensitive these small differences are;'),
])
print('ok')
