"""Okapi BM25 with Porter stemming."""
import math
import re
from collections import Counter, defaultdict

import numpy as np
import Stemmer

_STOP = set("a an and are as at be by for from has have in is it its of on or that the their "
            "there these this to was were which with".split())
_STEMMER = Stemmer.Stemmer("english")


def tokenize(text: str) -> list:
    words = [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in _STOP]
    return _STEMMER.stemWords(words)


class BM25:
    def __init__(self, texts: list, k1: float = 1.2, b: float = 0.75):
        docs = [tokenize(t) for t in texts]
        self.n = len(docs)
        self.k1 = k1
        lengths = np.array([len(d) for d in docs], dtype=np.float64)
        self.norm = k1 * (1 - b + b * lengths / max(lengths.mean(), 1.0))
        self.postings = defaultdict(list)
        for i, doc in enumerate(docs):
            for term, tf in Counter(doc).items():
                self.postings[term].append((i, tf))

    def scores(self, query: str) -> np.ndarray:
        out = np.zeros(self.n)
        for term in set(tokenize(query)):
            posting = self.postings.get(term)
            if not posting:
                continue
            idf = math.log(1 + (self.n - len(posting) + 0.5) / (len(posting) + 0.5))
            for i, tf in posting:
                out[i] += idf * tf * (self.k1 + 1) / (tf + self.norm[i])
        return out
