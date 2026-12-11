"""Figures for the IEEE conference paper, sized for the two-column layout (column 3.5 in, page 7.16 in).

Reads only aggregate results in results/ and, for the satisfaction-gap figure, the private label files in output/.
Run from the repository root:  python paper/make_figures.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "paper" / "figures"; OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 8,
                     "mathtext.fontset": "stix", "axes.spines.top": False, "axes.spines.right": False, "savefig.bbox": "tight", "savefig.dpi": 300})
TEAL, NAVY, ORANGE, GREY = "#13877A", "#1F3864", "#E07A1F", "#9AA5B1"


def ci(s):
    return tuple(float(x) for x in str(s).split(" - "))


# Fig. 1  QUEST-Net architecture (full page width) ---------------------------------------
fig, ax = plt.subplots(figsize=(7.16, 2.55)); ax.set_xlim(0, 14.3); ax.set_ylim(0, 5.1); ax.axis("off")


def box(x, y, w, h, text, fc, ec, size=7.6, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.1", fc=fc, ec=ec, lw=0.9))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, fontweight="bold" if bold else "normal", linespacing=1.25)


def arrow(x1, y1, x2, y2, ls="-"):
    ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", color="#333", lw=0.8, ls=ls, shrinkA=0, shrinkB=0, mutation_scale=8))


fields = [("Positive aspects", '"helps to buy seeds"'), ("Problems", '"no problems"'), ("Suggestions", '"increase the amount"')]
for (name, ex), y in zip(fields, [4.05, 2.55, 1.05]):
    box(0.05, y - 0.5, 2.9, 1.0, f"{name}\n{ex}", "#EEF3F8", NAVY)
    box(3.55, y - 0.5, 3.3, 1.0, "embedding $\\mathbf{e}_f$  ·  status $\\mathbf{s}_f$\ncues $\\mathbf{c}_f$  ·  question role $\\mathbf{r}_f$", "#E3F1EE", TEAL, size=7.4)
    arrow(2.95, y, 3.55, y)
    arrow(6.85, y, 7.55, 2.55 + (y - 2.55) * 0.3)
ax.text(1.5, 4.85, "Open-ended answers", ha="center", fontsize=8, fontweight="bold", color=NAVY)
ax.text(5.2, 4.85, "Field tokens", ha="center", fontsize=8, fontweight="bold", color=TEAL)
box(7.55, 1.85, 2.2, 1.4, "Gated fusion\nlearned weight\n$\\alpha_f$ per answer", "#FFF4E8", ORANGE, size=7.6)
box(10.55, 3.05, 3.65, 1.15, "Sentiment head\nPositive / Neutral / Negative\n(human labels, 400 respondents)", "#E3F1EE", TEAL)
box(10.55, 0.75, 3.65, 1.4, "Rating heads (training only)\noverall satisfaction + six aspect\nratings (all 971 non-test\nrespondents)", "#F3F3F3", GREY)
arrow(9.75, 2.8, 10.55, 3.6); arrow(9.75, 2.3, 10.55, 1.45, ls="--")
ax.text(5.2, 0.12, "field token $\\mathbf{t}_f$ per answer;  $\\mathbf{e}_f$: frozen sentence embedding;  $\\mathbf{s}_f$: answered / nil / blank;  $\\mathbf{c}_f$: agricultural cues",
        ha="center", fontsize=6.8, color="#333")
fig.savefig(OUT / "questnet.pdf"); fig.savefig(OUT / "questnet.png"); plt.close(fig)

# Fig. 2  test macro-F1 of proposed and benchmark models (column width) ---------------------
M = pd.read_csv(ROOT / "results" / "model_comparison.csv").set_index("method")
Q = pd.read_csv(ROOT / "results" / "questnet_summary.csv").set_index("variant")
P = pd.read_csv(ROOT / "results" / "proposed_model_summary.csv").set_index("variant")
rows = [("QUEST-Net (ours)", Q.loc["gated|0.5", "macro_f1"], ci(Q.loc["gated|0.5", "macro_f1_ci95"]), True),
        ("QSI-ModernBERT (ours)", P.loc["qsi+cfst", "macro_f1"], ci(P.loc["qsi+cfst", "macro_f1_ci95"]), True)]
for key, lab in [("Fine-tuned ModernBERT-base", "ModernBERT"), ("Claude Opus 5.5 (zero-shot)", "Claude (zero-shot)"),
                 ("LLM Dhenu2-In-Llama3.2-3B-Instruct (3-shot)", "Dhenu2-3B (3-shot)"), ("SetFit (all-mpnet-base-v2)", "SetFit"),
                 ("TF-IDF logistic regression", "TF-IDF + LR"), ("Fine-tuned deberta-v3-base", "DeBERTa-v3"),
                 ("RoBERTa Twitter (zero-shot)", "RoBERTa (zero-shot)"), ("LLM Qwen2.5-3B-Instruct (3-shot)", "Qwen2.5-3B (3-shot)"),
                 ("VADER + agri lexicon", "VADER + lexicon")]:
    rows.append((lab, M.loc[key, "macro_f1"], ci(M.loc[key, "macro_f1_ci95"]), False))
rows.sort(key=lambda r: r[1])
fig, ax = plt.subplots(figsize=(3.5, 2.75))
for i, (lab, f, (lo, hi), ours) in enumerate(rows):
    ax.barh(i, f, color=TEAL if ours else GREY, height=0.7)
    ax.errorbar(f, i, xerr=[[f - lo], [hi - f]], color="#222", capsize=1.8, lw=0.6)
    ax.text(hi + 0.015, i, f"{f:.3f}", va="center", fontsize=6.8, fontweight="bold" if ours else "normal")
ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=7); ax.set_xlim(0, 1.1)
ax.set_xlabel("Test macro-F1 (243 responses; bars: 95% bootstrap CI)", fontsize=7)
fig.savefig(OUT / "models.pdf"); fig.savefig(OUT / "models.png"); plt.close(fig)

# Fig. 3  satisfaction gap: rated vs written sentiment (column width) -----------------------
mst = pd.read_excel(ROOT / "output" / "sentiment_analysis_results.xlsx", sheet_name="Full Results")
mst["Source_Excel_Row"] = mst.index + 2
order = ["Positive", "Neutral", "Negative"]
dist = {}
for name, suf in [("Rating", ""), ("Text (ModernBERT)", ""), ("Text (QUEST-Net)", "_questnet")]:
    lab = pd.read_excel(ROOT / "output" / f"validated_sentiment{suf}.xlsx", sheet_name="Labels")
    L = lab.merge(mst[["Source_Excel_Row", "C2_satisfaction_polarity"]], on="Source_Excel_Row").dropna(subset=["validated_label", "C2_satisfaction_polarity"])
    col = "C2_satisfaction_polarity" if name == "Rating" else "validated_label"
    dist[name] = L[col].value_counts(normalize=True).mul(100).reindex(order).fillna(0)
fig, ax = plt.subplots(figsize=(3.5, 1.75))
colors = {"Positive": TEAL, "Neutral": "#C9D3DC", "Negative": "#C0392B"}
names = list(dist)[::-1]
for i, n in enumerate(names):
    left = 0
    for c in order:
        v = dist[n][c]; ax.barh(i, v, left=left, color=colors[c], height=0.62, label=c if i == 0 else None)
        if v >= 6: ax.text(left + v / 2, i, f"{v:.0f}%", ha="center", va="center", fontsize=6.8, color="white" if c != "Neutral" else "#222")
        left += v
ax.set_yticks(range(len(names)), names, fontsize=7); ax.set_xlim(0, 100); ax.set_xlabel("Share of respondents (%)", fontsize=7)
ax.legend(ncol=3, fontsize=6.8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.3))
fig.savefig(OUT / "gap.pdf"); fig.savefig(OUT / "gap.png"); plt.close(fig)
print("saved figures to", OUT)
