// Front matter: English cover, Hebrew cover, English abstract, Hebrew abstract, TOC.
const fs = require("fs");
const path = require("path");

exports.build = (dir) => {
  const J = (...p) => { const f = path.join(dir, ...p); return fs.existsSync(f) ? JSON.parse(fs.readFileSync(f, "utf8")) : null; };
  const V = J("results3", "variants.json"), K = J("results3", "skill.json"), A = J("results3", "ablation.json");
  const VL = J("large_none", "variants.json"), NW = J("news_ablation.json"), MM = J("..", "ml_models_3seeds.json") || J("..", "ml_models.json");
  const KL = J("large_none", "skill.json"), AL = J("large_ablation.json"), SO = J("social_ablation.json");
  const f2 = (x) => x.toFixed(2);
  const M = VL || V;
  const GP = "GP", ML1 = "ML (P_up>P_down)", HY1 = "Hybrid (P_up>P_down & GP)", BH = "Buy & hold";
  const B = [];
  const c = (text, size, bold, after, rtl) => B.push({ type: "center", text, size, bold, after, rtl });

  // ---- English cover (wording follows the college template "דף שער באנגלית לספר עבודת גמר")
  c("School of Software Engineering: Intelligent Systems", 28, true, 1400);
  c("Stock Market Trend Prediction Using ML Models with Psychological Factors", 40, true, 1000);
  c("A project report submitted toward the degree of", 26, false, 60);
  c("Master of Science in Intelligent Systems", 26, false, 1600);
  c("Student name: Ben Gornizky", 26, false, 160);
  c("Supervisor: Dr. Ami Hauptman", 26, false, 160);
  c("Advisor: ", 26, false, 160);
  c("Date: 19.11.2026", 26, false, 160);
  B.push({ type: "pagebreak" });
  B.push({ type: "h1", text: "Acknowledgments", noBreak: true });
  B.push({ type: "p", text: "I would like to thank my supervisor, Dr. Ami Hauptman, for the guidance and support throughout this project." });
  // ---- English abstract
  B.push({ type: "h1", text: "Abstract" });
  const g = M.lag1[GP].sharpe, m = M.lag1[ML1].sharpe, h = M.lag1[HY1].sharpe, b = M.lag1[BH].sharpe;
  const vx = A.no_external.GP_full_minus, vxl = AL ? AL.no_external.GP_full_minus : null;
  const pr = K.placebo[GP], prl = KL ? KL.placebo[GP] : null;
  B.push({ type: "p", text: `This thesis evaluates whether a hybrid of machine learning (ML) and genetic programming (GP), using technical and psychological indicators, can predict short- and medium-term stock trends better than ML alone while remaining interpretable. A LightGBM classifier predicts whether a stock will rise, fall or stay flat over the next five trading days. GP evolves a readable long/flat rule, and the hybrid holds a stock only when both agree. Ten large U.S. stocks from three sectors are studied over 2013-2023 with an expanding walk-forward protocol, a 21-day embargo, transaction costs, automated look-ahead tests and repetition over several random seeds.` });
  B.push({ type: "p", text: `Out of sample (2016-2023), with the larger GP setting, the mean Sharpe ratios are ${f2(g)} for GP, ${f2(m)} for ML, ${f2(h)} for the hybrid and ${f2(b)} for buy-and-hold, and no active strategy beats buy-and-hold on any stock. Placebo tests that keep each strategy's exposure but destroy its timing show that the ML classifier and the hybrid have no timing skill (AUC ${K.classifier.auc_up.toFixed(3)}); the hybrid filter reduces exposure and drawdown but not risk-adjusted return. In the reduced GP setting, GP showed a borderline timing effect (placebo percentile ${f2(pr.shift_pct)}) and the VIX was the one psychological input with a measurable contribution (removing it lowered the GP Sharpe ratio by ${f2(vx.diff)}, p = ${vx.p_wilcoxon.toFixed(3)})${prl && vxl ? `; neither effect replicated with a larger GP search and five seeds (placebo percentile ${f2(prl.shift_pct)}, p = ${prl.shift_wilcoxon_p.toFixed(2)}; VIX contribution ${f2(vxl.diff)}, p = ${vxl.p_wilcoxon.toFixed(2)})` : ""}. Price-derived behavioural statistics add nothing, and the ML model benefits from none of the psychological inputs.${NW ? " News sentiment scored with FinBERT" : ""}${NW && SO ? ", Google Trends search interest, Wikipedia page views and Twitter sentiment do" : NW ? " does" : ""}${NW ? " not improve either model." : ""} Results are similar across horizons of 1, 5 and 21 days, under a regression formulation, with pooled models for clusters of similar stocks${MM ? ", and with other model families (Random Forest, tuned LightGBM, LSTM, Transformer)" : ""}. A cup-and-handle event study shows no edge once a look-ahead error in the original detector is corrected. The main contribution is a strict, reproducible evaluation that separates genuine predictive skill from market exposure and from seed-specific luck, together with a documented account of how several implementation errors had inflated the results.` });
  B.push({ type: "p", text: "Keywords: stock trend prediction, genetic programming, LightGBM, hybrid models, investor sentiment, VIX, walk-forward validation, placebo test, interpretability." });

  B.push({ type: "toc" });
  B.push({ type: "h1", text: "Abbreviations" });
  B.push({ type: "table", widths: [2200, 6800], cols: ["Abbreviation", "Meaning"], rows: [
    ["AUC", "Area under the ROC curve"], ["B&H", "Buy-and-hold"], ["CAGR", "Compound annual growth rate"],
    ["DEAP", "Distributed Evolutionary Algorithms in Python"], ["FinBERT", "BERT language model fine-tuned on financial text"],
    ["FNSPID", "Financial News and Stock Price Integration Dataset"], ["GP", "Genetic programming"],
    ["IC", "Information coefficient (correlation of forecast and outcome)"], ["LightGBM", "Light Gradient Boosting Machine"],
    ["LLM", "Large language model"], ["LSTM", "Long short-term memory network"], ["MAE", "Mean absolute error"],
    ["ML", "Machine learning"], ["OOS", "Out of sample"], ["RF", "Random Forest"], ["RMSE", "Root mean squared error"],
    ["RQ", "Research question"], ["VIX", "CBOE Volatility Index"], ["bps", "Basis points (0.01%)"]] });
  B.push({ type: "lof" });
  B.push({ type: "lot" });
  return { front: B, back: buildBack() };

  function buildBack() {
    const B = [];
    const c = (text, size, bold, after, rtl) => B.push({ type: "center", text, size, bold, after, rtl });
  // ---- Hebrew abstract
  B.push({ type: "h1rtl", text: "תקציר" });
  B.push({ type: "rtl", text: `עבודה זו בודקת האם מודל היברידי, המשלב למידת מכונה (ML) ותכנות גנטי (GP) ומשתמש במדדים טכניים ופסיכולוגיים, מסוגל לחזות מגמות קצרות ובינוניות במניות טוב יותר ממודל ML בלבד, ובמקביל להישאר מוסבר וקריא. מסווג LightGBM חוזה אם מניה תעלה, תרד או תישאר יציבה בחמשת ימי המסחר הבאים. התכנות הגנטי מפתח כלל מסחר קריא שקובע אם להחזיק במניה, והמודל ההיברידי מחזיק במניה רק כששניהם מסכימים. המחקר נערך על עשר מניות אמריקאיות גדולות משלושה סקטורים בשנים 2013–2023, בפרוטוקול walk-forward מתרחב עם מרווח הפרדה של 21 יום, עלויות מסחר, בדיקות אוטומטיות נגד זליגת מידע מהעתיד, וחזרה על כל ניסוי עם כמה ערכי seed.` });
  B.push({ type: "rtl", text: `בתקופת המבחן (2016–2023), בתצורת ה-GP המוגדלת, יחס שארפ הממוצע הוא ${f2(g)} ל-GP, ${f2(m)} ל-ML, ${f2(h)} למודל ההיברידי ו-${f2(b)} לאסטרטגיית קנה-והחזק. אף אסטרטגיה פעילה לא עוקפת את קנה-והחזק באף מניה. מבחני placebo, השומרים על החשיפה של כל אסטרטגיה אך הורסים את התזמון שלה, מראים שלמסווג ה-ML ולמודל ההיברידי אין יכולת תזמון (AUC של ${K.classifier.auc_up.toFixed(3)}). המסנן ההיברידי מקטין את החשיפה ואת הירידה המקסימלית, אך לא משפר את התשואה המותאמת לסיכון. בתצורת ה-GP המוקטנת נמצא ל-GP אפקט תזמון גבולי (אחוזון placebo ${f2(pr.shift_pct)}), ומדד ה-VIX היה הגורם הפסיכולוגי היחיד בעל תרומה מדידה (הסרתו הורידה את יחס השארפ של GP ב-${f2(vx.diff)}, p = ${vx.p_wilcoxon.toFixed(3)})${prl && vxl ? `; שני האפקטים לא שוחזרו בחיפוש GP גדול יותר עם חמישה ערכי seed (אחוזון placebo ${f2(prl.shift_pct)}, p = ${prl.shift_wilcoxon_p.toFixed(2)}; תרומת VIX ${f2(vxl.diff)}, p = ${vxl.p_wilcoxon.toFixed(2)})` : ""}. מדדים התנהגותיים המחושבים מהמחיר לא תורמים, ומודל ה-ML לא נהנה מאף אחד מהגורמים הפסיכולוגיים.${NW ? " גם סנטימנט חדשות שחושב באמצעות FinBERT" : ""}${NW && SO ? ", עניין בחיפוש ב-Google Trends, צפיות בוויקיפדיה וסנטימנט בטוויטר" : ""}${NW ? " לא משפרים אף אחד מהמודלים." : ""} התוצאות דומות באופקים של 1, 5 ו-21 ימים, בניסוח כבעיית רגרסיה, ובמודלים משותפים לאשכולות של מניות דומות${MM ? ", וגם עם משפחות מודלים אחרות (Random Forest, LightGBM מכוונן, LSTM ו-Transformer)" : ""}. מחקר אירועים על תבנית "ספל וידית" (cup-and-handle) לא מראה יתרון לאחר תיקון טעות של זליגת מידע מהעתיד בגלאי המקורי. התרומה העיקרית של העבודה היא הערכה קפדנית וניתנת לשחזור, המפרידה בין יכולת חיזוי אמיתית לבין חשיפה לשוק עולה ולבין מזל של seed מסוים, יחד עם תיעוד של האופן שבו כמה טעויות מימוש ניפחו את התוצאות.` });
  B.push({ type: "rtl", text: "מילות מפתח: חיזוי מגמות מניות, תכנות גנטי, LightGBM, מודלים היברידיים, סנטימנט משקיעים, VIX, walk-forward, מבחן placebo, הסברתיות." });
    B.push({ type: "pagebreak" });
  // ---- Hebrew cover (template "דף שער בעברית לספר עבודת גמר")
  c("בית הספר להנדסת תוכנה", 28, true, 60, true);
  c("החוג למערכות תבוניות", 28, true, 1400, true);
  c("שם העבודה:", 26, false, 120, true);
  c("חיזוי מגמות בשוק ההון באמצעות מודלי למידת מכונה וגורמים פסיכולוגיים", 36, true, 1000, true);
  c("חיבור על עבודת גמר למילוי חלקי של הדרישות לקבלת", 26, false, 60, true);
  c("תואר M.Sc. במערכות תבוניות", 26, false, 1600, true);
  c("שם הסטודנט: בן גורניצקי", 26, false, 160, true);
  c("שם המנחה: ד\"ר עמי הופטמן", 26, false, 160, true);
  c("יועץ מומחה: ", 26, false, 160, true);
  c("תאריך הגשה: 19.11.2026", 26, false, 160, true);

    return B;
  }
};
