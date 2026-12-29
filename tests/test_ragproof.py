"""Offline tests: no downloads, fake models stand in for the neural ones."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
import pytest

from ragproof import data, metrics
from ragproof.bm25 import BM25, tokenize
from ragproof.generate import generate
from ragproof.grounding import check_claims, evaluate_answer, split_sentences, windows
from ragproof.retrieval import Retriever, rrf


def test_tokenize_stems_and_drops_stopwords():
    assert tokenize("The patients were treated") == ["patient", "treat"]


def test_bm25_prefers_matching_document():
    scores = BM25(["aspirin lowers stroke risk", "vitamin d and bone density"]).scores("stroke and aspirin")
    assert scores[0] > scores[1] == 0


def test_rrf_rewards_agreement():
    assert rrf([[1, 2, 3], [2, 3, 1]])[0] == 2


class FakeEmbedder:
    def encode(self, texts, is_query=False):
        return np.array([[t.count("heart"), t.count("bone")] for t in texts], float)


class FakeReranker:
    def score(self, pairs):
        return np.array([1.0 if "trial" in passage else 0.1 for _, passage in pairs])


@pytest.mark.parametrize("method", ["bm25", "dense", "hybrid", "rerank"])
def test_every_method_returns_k_documents(method):
    retriever = Retriever(["heart drug", "bone drug", "heart trial"], FakeEmbedder(), FakeReranker())
    hits = retriever.search("heart", method, k=2)
    assert len(hits) == 2
    if method == "rerank":
        assert hits[0] == 2


def test_unknown_method_raises():
    with pytest.raises(ValueError):
        Retriever(["a"], FakeEmbedder()).search("a", "magic")


def test_ranking_metrics():
    ranked, relevant = ["x", "a", "y", "b"], {"a", "b"}
    assert metrics.recall_at_k(ranked, relevant, 2) == 0.5
    assert metrics.precision_at_k(ranked, relevant, 4) == 0.5
    assert metrics.mrr_at_k(ranked, relevant, 10) == 0.5
    assert metrics.ndcg_at_k(["a", "b"], relevant, 10) == pytest.approx(1.0)


def test_auroc_and_f1():
    assert metrics.auroc([1, 1, 0, 0], [0.9, 0.8, 0.2, 0.1]) == 1.0
    assert metrics.auroc([1, 0], [0.5, 0.5]) == 0.5
    assert metrics.precision_recall_f1([1, 1, 0], [1, 0, 0]) == pytest.approx((1.0, 0.5, 2 / 3))


def test_sentences_and_windows():
    assert split_sentences("Dose was 2.5 mg. It worked.") == ["Dose was 2.5 mg.", "It worked."]
    assert windows(["a", "b", "c"], 2) == ["a b", "b c"]
    assert windows(["a", "b"], 0) == ["a b"]


class FakeNLI:
    """Entails a claim found in the premise; contradicts 'no X' when the premise has X."""

    def predict(self, pairs):
        return np.array([[float(h.rstrip(".") in p), float(h.startswith("No ") and h[3:].rstrip(".") in p)]
                         for p, h in pairs])


def test_evaluate_answer_labels_each_sentence():
    result = evaluate_answer("q", "Aspirin helps. No fever. Cats fly.", ["Aspirin helps. fever was seen."],
                             FakeNLI(), FakeReranker(), window=0, threshold=0.5)
    assert [s["verdict"] for s in result["sentences"]] == ["supported", "contradicted", "unsupported"]
    assert result["faithfulness"] == pytest.approx(0.333)
    assert result["hallucination_rate"] == pytest.approx(0.667)


def test_no_context_means_unsupported():
    assert check_claims(FakeNLI(), [("x", [])], 1) == [(0.0, 0.0)]


def test_empty_answer():
    result = evaluate_answer("q", "  ", ["ctx."], FakeNLI(), FakeReranker(), window=0, threshold=0.5)
    assert result["faithfulness"] == 0.0 and result["sentences"] == []


def test_grounding_pairs_labels():
    corpus = {d: {"title": d, "sentences": ["s."]} for d in ("1", "2")}
    claims = [{"claim": "c", "cited_doc_ids": [1, 2], "evidence": {"1": [{"label": "CONTRADICT"}]}}]
    assert [p["label"] for p in data.grounding_pairs(claims, corpus)] == ["CONTRADICT", "NOINFO"]


def test_generate_talks_to_openai_compatible_server():
    seen = {}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            seen["path"] = self.path
            seen["body"] = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            payload = json.dumps({"choices": [{"message": {"content": " ok "}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.handle_request, daemon=True).start()
    assert generate("q?", ["passage"], f"http://127.0.0.1:{server.server_port}/v1", "m") == "ok"
    server.server_close()
    assert seen["path"] == "/v1/chat/completions" and seen["body"]["model"] == "m"
