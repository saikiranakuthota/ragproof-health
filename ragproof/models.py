"""Small open models run on CPU through ONNX Runtime (no PyTorch needed).

Revisions are pinned so results can be reproduced.
"""
import hashlib
import json
import os
import sqlite3

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

EMBEDDER = ("BAAI/bge-small-en-v1.5", "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a")
RERANKER = ("cross-encoder/ms-marco-MiniLM-L6-v2", "233902d25c440f23af6f7d6e94d2946bac0bee0a")
NLI = ("cross-encoder/nli-deberta-v3-xsmall", "a150876415327c80daeff35ca6f68f5ed8cf5c24")


# int8 weights: several times faster on CPU. quint8_avx2 runs on any AVX2 machine.
QUANTIZED = "onnx/model_quint8_avx2.onnx"


def _sigmoid(x):
    return 1 / (1 + np.exp(-x))


class _OnnxModel:
    def __init__(self, repo: str, revision: str, max_length: int = 512,
                 weights: str = "onnx/model.onnx"):
        self.name = f"{repo}@{revision}"
        if weights != "onnx/model.onnx":
            self.name += ":" + weights
        def get(name):
            return hf_hub_download(repo, name, revision=revision)

        self.tokenizer = Tokenizer.from_file(get("tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=max_length)
        with open(get("config.json")) as handle:
            self.config = json.load(handle)
        self.tokenizer.enable_padding(pad_id=self.config.get("pad_token_id") or 0)
        options = ort.SessionOptions()
        options.enable_cpu_mem_arena = False  # keeps memory flat on small machines
        self.session = ort.InferenceSession(get(weights), options, providers=["CPUExecutionProvider"])
        self.inputs = {i.name for i in self.session.get_inputs()}

    def outputs(self, items: list, batch_size: int = 8) -> np.ndarray:
        """One output row per item, cached on disk so interrupted benchmarks resume."""
        keys = [hashlib.sha1(json.dumps([self.name, item]).encode()).hexdigest() for item in items]
        db = sqlite3.connect(os.environ.get("RAGPROOF_CACHE", ".ragproof_cache.sqlite"))
        db.execute("CREATE TABLE IF NOT EXISTS out (key TEXT PRIMARY KEY, value BLOB)")
        rows = {}
        for start in range(0, len(keys), 500):
            chunk = keys[start:start + 500]
            marks = ",".join("?" * len(chunk))
            rows.update(db.execute(f"SELECT key, value FROM out WHERE key IN ({marks})", chunk))
        size = lambda i: len(items[i]) if isinstance(items[i], str) else sum(map(len, items[i]))
        todo = sorted((i for i, k in enumerate(keys) if k not in rows), key=size)
        for start in range(0, len(todo), batch_size):
            idx = todo[start:start + batch_size]
            enc = self.tokenizer.encode_batch([items[i] for i in idx])
            feed = {"input_ids": [e.ids for e in enc],
                    "attention_mask": [e.attention_mask for e in enc],
                    "token_type_ids": [e.type_ids for e in enc]}
            feed = {k: np.array(v, dtype=np.int64) for k, v in feed.items() if k in self.inputs}
            out = self.session.run(None, feed)[0]
            if out.ndim == 3:
                out = out[:, 0]  # CLS pooling, as in the embedding model card
            new = {keys[i]: row.astype(np.float32).tobytes() for i, row in zip(idx, out)}
            rows.update(new)
            with db:
                db.executemany("INSERT OR REPLACE INTO out VALUES (?, ?)", new.items())
        db.close()
        return np.stack([np.frombuffer(rows[k], dtype=np.float32) for k in keys])


class Embedder(_OnnxModel):
    QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

    def __init__(self):
        super().__init__(*EMBEDDER)

    def encode(self, texts: list, is_query: bool = False, batch_size: int = 8) -> np.ndarray:
        if is_query:
            texts = [self.QUERY_PREFIX + t for t in texts]
        out = self.outputs(texts, batch_size)
        return out / np.linalg.norm(out, axis=1, keepdims=True)


class Reranker(_OnnxModel):
    def __init__(self):
        super().__init__(*RERANKER, weights=QUANTIZED)

    def score(self, pairs: list, batch_size: int = 8) -> np.ndarray:
        """Relevance in [0, 1] for each (query, passage) pair."""
        if not pairs:
            return np.zeros(0)
        return _sigmoid(self.outputs(pairs, batch_size)[:, 0].astype(np.float64))


class NLIModel(_OnnxModel):
    def __init__(self):
        super().__init__(*NLI, weights=QUANTIZED)
        self.labels = {v.lower(): int(k) for k, v in self.config["id2label"].items()}

    def predict(self, pairs: list, batch_size: int = 8) -> np.ndarray:
        """For each (premise, hypothesis): [p_entailment, p_contradiction]."""
        logits = self.outputs(pairs, batch_size).astype(np.float64)
        z = np.exp(logits - logits.max(axis=1, keepdims=True))
        p = z / z.sum(axis=1, keepdims=True)
        return p[:, [self.labels["entailment"], self.labels["contradiction"]]]
