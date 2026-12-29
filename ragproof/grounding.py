"""Is each sentence of an answer backed by the retrieved context?

Every answer sentence is checked with an NLI model against short windows of each
context passage. The sentence gets the verdict:

  supported     some window entails it
  contradicted  not supported, and some window contradicts it (probability >= 0.5)
  unsupported   neither

faithfulness       = supported sentences / all sentences
hallucination_rate = 1 - faithfulness
answer_relevance   = cross-encoder score of (question, answer)

"hallucination" here means "not backed by the retrieved context", which is not the
same as "false in the real world".
"""
import re

# Chosen on the SciFact TRAIN split only (see results/faithfulness.json).
DEFAULT_WINDOW = 2
DEFAULT_THRESHOLD = 0.06  # entailment needed to count as supported
CONTRADICTION_THRESHOLD = 0.5  # fixed, not tuned


def split_sentences(text: str) -> list:
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])", text.strip())
    return [p.strip() for p in parts if p.strip()]


def windows(sentences: list, size: int) -> list:
    """Overlapping windows of `size` sentences. size=0 means the whole passage."""
    if size <= 0 or len(sentences) <= size:
        return [" ".join(sentences)]
    return [" ".join(sentences[i:i + size]) for i in range(len(sentences) - size + 1)]


def check_claims(nli, items: list, window: int) -> list:
    """items: [(claim, [passage sentences, ...])] -> [(max_entailment, max_contradiction)]."""
    pairs, owner = [], []
    for i, (claim, passages) in enumerate(items):
        for sentences in passages:
            for premise in windows(sentences, window):
                pairs.append((premise, claim))
                owner.append(i)
    probs = nli.predict(pairs) if pairs else []
    best = [[0.0, 0.0] for _ in items]
    for i, (entail, contra) in zip(owner, probs):
        best[i][0] = max(best[i][0], float(entail))
        best[i][1] = max(best[i][1], float(contra))
    return [tuple(b) for b in best]


def verdict(entail: float, contra: float, threshold: float) -> str:
    if entail >= threshold:
        return "supported"
    return "contradicted" if contra >= CONTRADICTION_THRESHOLD else "unsupported"


def evaluate_answer(question: str, answer: str, contexts: list, nli, reranker,
                    window: int = None, threshold: float = None) -> dict:
    window = DEFAULT_WINDOW if window is None else window
    threshold = DEFAULT_THRESHOLD if threshold is None else threshold
    sentences = split_sentences(answer)
    passages = [split_sentences(c) for c in contexts if c.strip()]
    scores = check_claims(nli, [(s, passages) for s in sentences], window)
    rows = [{"sentence": s, "verdict": verdict(e, c, threshold),
             "entailment": round(e, 3), "contradiction": round(c, 3)}
            for s, (e, c) in zip(sentences, scores)]
    supported = sum(r["verdict"] == "supported" for r in rows)
    faithfulness = supported / len(rows) if rows else 0.0
    return {"faithfulness": round(faithfulness, 3),
            "hallucination_rate": round(1 - faithfulness, 3) if rows else 0.0,
            "answer_relevance": round(float(reranker.score([(question, answer)])[0]), 3) if rows else 0.0,
            "sentences": rows}
