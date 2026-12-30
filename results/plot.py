"""Draw results/summary.png from the benchmark JSON files.

Run from the repository root: python results/plot.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
retrieval = json.loads((HERE / "retrieval.json").read_text())
checks = json.loads((HERE / "faithfulness.json").read_text())["dev"]

fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2))

methods = {"bm25": "BM25", "dense": "Dense", "hybrid": "Hybrid", "rerank": "Hybrid\n+ rerank"}
scores = [retrieval["methods"][m]["ndcg@10"] for m in methods]
bars = left.bar(list(methods.values()), scores,
                color=["#9aa5b1", "#9aa5b1", "#2f6fed", "#d9822b"])
left.bar_label(bars, fmt="%.3f", padding=3)
left.set_ylim(0, 0.85)
left.set_title("Retrieval, SciFact nDCG@10 (higher is better)", fontsize=11)

groups = {"CONTRADICT": "Contradicting\nabstract", "NOINFO": "No evidence\nin abstract"}
width = 0.38
for offset, key, label, color in [
    (-width / 2, "cosine_similarity_baseline", "Cosine similarity", "#9aa5b1"),
    (width / 2, "nli", "NLI check", "#2f6fed"),
]:
    values = [100 * checks[key]["accepted_as_supported"][g] for g in groups]
    bars = right.bar([i + offset for i in range(len(groups))], values, width,
                     label=label, color=color)
    right.bar_label(bars, fmt="%.0f%%", padding=3)
right.set_xticks(range(len(groups)), list(groups.values()))
right.set_ylim(0, 85)
right.set_title("Claims wrongly accepted as supported (lower is better)", fontsize=11)
right.legend(frameon=False)

for axis in (left, right):
    axis.spines[["top", "right"]].set_visible(False)
fig.tight_layout(w_pad=4)
fig.savefig(HERE / "summary.png", dpi=150, facecolor="white")
