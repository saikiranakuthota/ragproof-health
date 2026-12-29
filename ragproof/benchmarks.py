"""The three experiments reported in the README."""
import numpy as np

from . import data, metrics
from .grounding import check_claims
from .models import Embedder, NLIModel, Reranker
from .retrieval import Retriever

METHODS = ("bm25", "dense", "hybrid", "rerank")
WINDOWS = (0, 1, 2)
TUNING_CLAIMS = 400  # first N train claims, enough to pick a window and threshold on CPU


def bench_retrieval() -> dict:
    corpus = data.load_corpus()
    ids = list(corpus)
    queries = data.retrieval_queries(data.load_claims("dev"))
    embedder = Embedder()
    retriever = Retriever([data.doc_text(corpus[i]) for i in ids], embedder, Reranker())
    vectors = embedder.encode([q for q, _ in queries], is_query=True)
    per_query, table = {}, {}
    for method in METHODS:
        rows = []
        for (query, relevant), vector in zip(queries, vectors):
            ranked = [ids[i] for i in retriever.search(query, method, query_vector=vector)]
            rows.append({"recall@5": metrics.recall_at_k(ranked, relevant, 5),
                         "recall@10": metrics.recall_at_k(ranked, relevant, 10),
                         "precision@5": metrics.precision_at_k(ranked, relevant, 5),
                         "mrr@10": metrics.mrr_at_k(ranked, relevant, 10),
                         "ndcg@10": metrics.ndcg_at_k(ranked, relevant, 10)})
        per_query[method] = rows
        table[method] = {name: round(float(np.mean([r[name] for r in rows])), 4) for name in rows[0]}
        print(method, table[method], flush=True)
    comparisons = {}
    for base, new in (("bm25", "hybrid"), ("dense", "hybrid"), ("hybrid", "rerank"), ("bm25", "rerank")):
        for name in ("ndcg@10", "recall@10", "precision@5"):
            mean, low, high = metrics.bootstrap_diff([r[name] for r in per_query[base]],
                                                     [r[name] for r in per_query[new]])
            comparisons[f"{new} - {base} ({name})"] = [round(mean, 4), round(low, 4), round(high, 4)]
    return {"dataset": "SciFact dev claims", "queries": len(queries), "documents": len(ids),
            "methods": table, "paired_bootstrap_95ci": comparisons}


def bench_faithfulness() -> dict:
    """How good is the hallucination detector itself? Tune on train, report on dev."""
    corpus = data.load_corpus()
    train = data.grounding_pairs(data.load_claims("train")[:TUNING_CLAIMS], corpus)
    dev = data.grounding_pairs(data.load_claims("dev"), corpus)
    nli = NLIModel()
    truth = {s: np.array([p["label"] == "SUPPORT" for p in pairs]) for s, pairs in
             (("train", train), ("dev", dev))}

    def run(pairs, window):
        return np.array(check_claims(nli, [(p["claim"], [p["sentences"]]) for p in pairs], window))

    search = {}
    for window in WINDOWS:
        scores = run(train, window)[:, 0]
        threshold = metrics.best_f1_threshold(truth["train"], scores)
        f1 = metrics.precision_recall_f1(truth["train"], scores >= threshold)[2]
        search[window] = (f1, threshold)
        print(f"train window={window} f1={f1:.3f} threshold={threshold:.2f}", flush=True)
    window = max(search, key=lambda w: search[w][0])
    threshold = search[window][1]

    embedder = Embedder()

    def cosine(pairs):
        claims = embedder.encode([p["claim"] for p in pairs], is_query=True)
        docs = embedder.encode([" ".join(p["sentences"]) for p in pairs])
        return (claims * docs).sum(axis=1)

    cos_train = cosine(train)
    cos_threshold = metrics.best_f1_threshold(truth["train"], cos_train)

    dev_scores = run(dev, window)
    labels = np.array([p["label"] for p in dev])

    def report(scores, limit):
        p, r, f1 = metrics.precision_recall_f1(truth["dev"], scores >= limit)
        # How often each kind of pair is wrongly or rightly accepted as supported.
        accepted = {l: round(float((scores[labels == l] >= limit).mean()), 3)
                    for l in ("SUPPORT", "CONTRADICT", "NOINFO")}
        return {"precision": round(p, 3), "recall": round(r, 3), "f1": round(f1, 3),
                "auroc": round(metrics.auroc(truth["dev"], scores), 3),
                "accepted_as_supported": accepted, "threshold": round(limit, 2)}

    accept_all = metrics.precision_recall_f1(truth["dev"], np.ones(len(dev), bool))
    return {"dataset": "SciFact claim/abstract pairs",
            "train_pairs": len(train), "dev_pairs": len(dev),
            "dev_label_counts": {l: int((labels == l).sum()) for l in ("SUPPORT", "CONTRADICT", "NOINFO")},
            "selected_window": window, "selected_threshold": round(threshold, 2),
            "train_window_search": {str(w): {"f1": round(f, 3), "threshold": round(t, 2)}
                                    for w, (f, t) in search.items()},
            "dev": {"nli": report(dev_scores[:, 0], threshold),
                    "cosine_similarity_baseline": report(cosine(dev), cos_threshold),
                    "accept_everything_f1": round(accept_all[2], 3)}}


def bench_relevance() -> dict:
    """Can the relevance score tell an answer to this question from an answer to a similar one?"""
    rows = data.load_pubmedqa()[:500]
    embedder, reranker = Embedder(), Reranker()
    vectors = embedder.encode([r["question"] for r in rows])
    similarity = vectors @ vectors.T
    np.fill_diagonal(similarity, -1)
    nearest = similarity.argmax(axis=1)  # hard negative: the closest other question
    good = reranker.score([(r["question"], r["answer"]) for r in rows])
    bad = reranker.score([(r["question"], rows[j]["answer"]) for r, j in zip(rows, nearest)])
    return {"dataset": "PubMedQA, first 500 by id", "questions": len(rows),
            "auroc_matched_vs_nearest_question_answer":
                round(metrics.auroc([1] * len(rows) + [0] * len(rows), np.concatenate([good, bad])), 3),
            "paired_accuracy": round(float((good > bad).mean()), 3),
            "median_score_matched": round(float(np.median(good)), 3),
            "median_score_mismatched": round(float(np.median(bad)), 3)}
