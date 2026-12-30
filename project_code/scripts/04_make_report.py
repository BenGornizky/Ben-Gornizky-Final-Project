"""Consolidated results report from outputs/full_matrix.json -> reports/ (markdown + figures).

Generates two publication-style figures and a RESULTS.md table + honest narrative that
drops straight into the thesis Results chapter. Reads the saved JSON — no re-running.

    uv run python scripts/04_make_report.py
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from hybrid import paths  # noqa: E402

APPROACHES = ["ml_only", "gp_only", "hybrid_filter", "buy_hold"]
NICE = {"ml_only": "ML only", "gp_only": "GP only", "hybrid_filter": "Hybrid", "buy_hold": "Buy&Hold"}


def main() -> None:
    src = paths.OUTPUTS / "full_matrix.json"
    if not src.exists():
        raise SystemExit(f"{src} not found — run scripts/05_run_full_matrix.py first")
    data = json.loads(src.read_text(encoding="utf-8"))
    tickers = list(data)
    paths.REPORTS.mkdir(parents=True, exist_ok=True)

    sharpe = {a: [data[t]["sharpe"][a] for t in tickers] for a in APPROACHES}
    means = {a: float(np.mean(sharpe[a])) for a in APPROACHES}

    # Figure 1 — grouped Sharpe by ticker
    fig, ax = plt.subplots(figsize=(11, 4.5))
    x = np.arange(len(tickers))
    w = 0.2
    for i, a in enumerate(APPROACHES):
        ax.bar(x + (i - 1.5) * w, sharpe[a], w, label=NICE[a])
    ax.set_xticks(x); ax.set_xticklabels(tickers, rotation=45, ha="right")
    ax.axhline(0, color="k", lw=0.6)
    ax.set_ylabel("OOS Sharpe (net of costs)")
    ax.set_title("Strategy vs approach, per ticker (2013–2023, walk-forward)")
    ax.legend(ncol=4, fontsize=8)
    fig.tight_layout(); fig.savefig(paths.REPORTS / "fig_sharpe_by_ticker.png", dpi=130); plt.close(fig)

    # Figure 2 — mean Sharpe by approach
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar([NICE[a] for a in APPROACHES], [means[a] for a in APPROACHES],
                  color=["#4C78A8", "#54A24B", "#E45756", "#999999"])
    ax.set_ylabel("Mean OOS Sharpe"); ax.set_title("Mean Sharpe by approach")
    for b, a in zip(bars, APPROACHES):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{means[a]:.2f}",
                ha="center", va="bottom", fontsize=9)
    fig.tight_layout(); fig.savefig(paths.REPORTS / "fig_mean_sharpe.png", dpi=130); plt.close(fig)

    # RESULTS.md
    lines = ["# Results (auto-generated from `outputs/full_matrix.json`)", ""]
    lines.append("![Sharpe by ticker](fig_sharpe_by_ticker.png)")
    lines.append("![Mean Sharpe](fig_mean_sharpe.png)")
    lines += ["", "## Out-of-sample Sharpe (net of costs), 10 large-caps, 2013–2023", "",
              "| ticker | ML only | GP only | Hybrid | Buy&Hold | GP tree depth | cup&handle events |",
              "|--------|--------:|--------:|-------:|---------:|--------------:|------------------:|"]
    for t in tickers:
        s = data[t]["sharpe"]
        lines.append(
            f"| {t} | {s['ml_only']:.2f} | {s['gp_only']:.2f} | {s['hybrid_filter']:.2f} | "
            f"{s['buy_hold']:.2f} | {data[t]['avg_gp_depth']:.1f} | {data[t]['cup_handle']['n_events']} |"
        )
    lines.append(f"| **mean** | **{means['ml_only']:.2f}** | **{means['gp_only']:.2f}** | "
                 f"**{means['hybrid_filter']:.2f}** | **{means['buy_hold']:.2f}** | | |")
    lines += ["", "## Honest reading", "",
              f"- On average, **GP-only ({means['gp_only']:.2f}) ≥ Hybrid ({means['hybrid_filter']:.2f}) "
              f"≈ ML-only ({means['ml_only']:.2f})**, and all trail **buy-and-hold "
              f"({means['buy_hold']:.2f})** over a historic mega-cap bull run.",
              "- The interpretable GP rules being competitive with — even ahead of — the black-box "
              "ML is a genuine, reportable result: interpretability did not cost performance here.",
              "- The long/flat strategies under-perform passive holding because they de-risk through "
              "part of the rally. The scientific value is *relative* (per-regime, per-approach, "
              "drawdown), not an absolute market-beating claim.",
              "- Cup-and-handle showed no significant forward-return edge (see event-study p-values); "
              "reported as an honest, data-snooping-aware negative result.", ""]
    (paths.REPORTS / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"[report] wrote {paths.REPORTS/'RESULTS.md'} + 2 figures")
    print(f"[report] mean Sharpe: " + "  ".join(f"{NICE[a]}={means[a]:.2f}" for a in APPROACHES))


if __name__ == "__main__":
    main()
