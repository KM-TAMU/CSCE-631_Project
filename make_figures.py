"""Figures for the double-auction project. Reads results/data_*.json and results/final_summary.json.

  python make_figures.py          # writes figures/*.png
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import auction_eval as ae

OUT, FIG = os.environ.get("RESULTS_DIR", "results"), os.environ.get("FIG_DIR", "figures")
NAMES = {"direct": "Direct", "cot": "Chain-of-Thought", "ptbr": "Predict-then-Best-Respond"}
COLORS = {"direct": "#1b6ca8", "cot": "#d98324", "ptbr": "#3a8a4d"}


def load(name):
    with open(os.path.join(OUT, f"data_{name}.json")) as f:
        return json.load(f)


def fig_bid_lines(name, scale, title, eq_label="equilibrium"):
    d = load(name)
    rounds = [tuple(r) for r in d["rounds"]]
    fig, axes = plt.subplots(2, 3, figsize=(10, 6), sharex=True, sharey=True)
    for col, st in enumerate(ae.STYLES):
        for row, (role, xs, bs, eq) in enumerate((("Buyer bid", [v for v, c in rounds], d["B"][st], lambda x: ae.eq_bid(x, scale)),
                                                  ("Seller ask", [c for v, c in rounds], d["S"][st], lambda x: ae.eq_ask(x, scale)))):
            ax = axes[row][col]
            pts = [(x / scale, b / scale) for x, b in zip(xs, bs) if b is not None]
            ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=14, color=COLORS[st], alpha=0.7)
            sl, ic = ae.bid_line(xs, bs)
            grid = [0, 1]
            ax.plot(grid, [(sl * g * scale + ic) / scale for g in grid], color=COLORS[st], lw=2, label="fitted line")
            ax.plot(grid, [eq(g * scale) / scale for g in grid], "k--", lw=1.2, label=eq_label)
            ax.plot(grid, grid, color="grey", lw=1, ls=":", label="truthful")
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1.02)
            ax.set_title(f"{NAMES[st]}\n{role}", fontsize=9)
            if col == 0:
                ax.set_ylabel(f"{role.split()[0]} number (share of scale)")
            ax.set_xlabel("private " + ("cost" if row else "value") + " (share of scale)", fontsize=8)
    axes[0][0].legend(fontsize=7, loc="upper left")
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, f"bid_lines_{name}.png"), dpi=170)
    plt.close(fig)


def fig_heatmaps(summary):
    cells = summary["main"]["cells"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for ax, (key, title) in zip(axes, (("eff", "Efficiency"), ("buyer", "Buyer mean surplus"), ("seller", "Seller mean surplus"))):
        M = cells[key]
        im = ax.imshow(M, cmap="viridis")
        ax.set_xticks(range(3), [NAMES[s].replace("Predict-then-Best-Respond", "Predict-then-\nBest-Respond").replace("Chain-of-Thought", "Chain-of-\nThought") for s in ae.STYLES], fontsize=7)
        ax.set_yticks(range(3), [NAMES[s].replace("Predict-then-Best-Respond", "Predict-then-\nBest-Respond").replace("Chain-of-Thought", "Chain-of-\nThought") for s in ae.STYLES], fontsize=7)
        ax.set_xlabel("Seller's prompting style", fontsize=8)
        ax.set_ylabel("Buyer's prompting style", fontsize=8)
        ax.set_title(title, fontsize=9)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{M[i][j]:.3f}" if key != "eff" else f"{M[i][j]:.2f}", ha="center", va="center", color="white", fontsize=8)
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "heatmaps_main.png"), dpi=170)
    plt.close(fig)


def fig_tokens(summary):
    f = summary["main"]["failures"]
    fig, ax = plt.subplots(figsize=(5, 3.2))
    ax.bar([NAMES[s].replace("Predict-then-Best-Respond", "Predict-then-\nBest-Respond").replace("Chain-of-Thought", "Chain-of-\nThought") for s in ae.STYLES],
           [f[s]["tokens_out_per_call"] for s in ae.STYLES], color=[COLORS[s] for s in ae.STYLES])
    ax.set_ylabel("output tokens per call")
    ax.set_title("Reply length by prompting style", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "tokens_per_call.png"), dpi=170)
    plt.close(fig)


def fig_contrasts(summary):
    c = summary["main"]["column_contrasts"]
    labels = list(c.keys())
    means = [c[k][0] for k in labels]
    hws = [c[k][1] for k in labels]
    short = {"direct": "Direct", "cot": "CoT", "ptbr": "PtBR"}
    ticks = []
    for k in labels:
        role, rest = k.split(": ")
        pair, opp = rest.split(" | ")
        x, y = pair.split(" - ")
        other = "seller" if role == "buyer" else "buyer"
        ticks.append(f"{role.capitalize()} {short[x]} - {short[y]} ({other} {short[opp]})")
    fig, ax = plt.subplots(figsize=(7, 5.4))
    ypos = list(range(len(labels)))[::-1]
    ax.errorbar(means, ypos, xerr=hws, fmt="o", color="#1b6ca8", capsize=3)
    ax.axvline(0, color="grey", lw=1)
    ax.set_yticks(ypos, ticks, fontsize=8)
    ax.set_xlabel("paired difference in mean surplus (95% interval)")
    ax.set_title(f"Within-column and within-row contrasts, R={summary['main']['R']}", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "paired_contrasts.png"), dpi=170)
    plt.close(fig)


def main():
    with open(os.path.join(OUT, "final_summary.json")) as f:
        summary = json.load(f)
    os.makedirs(FIG, exist_ok=True)
    if "main" in summary:
        fig_bid_lines("main", 1, "Bids against values (main run, shared replies)")
        fig_heatmaps(summary)
        fig_tokens(summary)
        fig_contrasts(summary)
    if "holdout" in summary:
        fig_bid_lines("holdout", ae_scale(summary), "Bids against values, rescaled holdout (axes shown as share of [0, 37])")
    if "posted" in summary:
        fig_bid_lines("posted", 1, "Posted-price control at 0.50 (truthful reporting is optimal)", eq_label="auction equilibrium")
    print("figures written to", FIG)


def ae_scale(summary):
    return summary["holdout"]["scale"]


if __name__ == "__main__":
    main()
