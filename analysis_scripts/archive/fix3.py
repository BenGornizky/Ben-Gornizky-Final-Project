s=open('content_results.js',encoding='utf8').read()
a='results were also found not to be exactly reproducible for the GP component when the same seed is rerun (under investigation);'
b='the pipeline is deterministic (two identical runs on AAPL gave identical results), but the ML Sharpe ratios in the original implementation\'s result files could not be reproduced (for AAPL 0.30 there versus 0.72 here, while GP and buy-and-hold matched closely), so only the results re-run in this study are reported;'
assert a in s; open('content_results.js','w',encoding='utf8').write(s.replace(a,b)); print('ok')
