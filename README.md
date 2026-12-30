# ragproof-health

[![tests](https://github.com/saikiranakuthota/ragproof-health/actions/workflows/tests.yml/badge.svg)](https://github.com/saikiranakuthota/ragproof-health/actions/workflows/tests.yml)

**Healthcare AI that proves its answers.** A small toolkit that measures two things a biomedical RAG system has to get right: did it retrieve the right evidence, and is every sentence of the answer backed by that evidence?

- Retrieval: BM25, dense (bge-small), hybrid (reciprocal rank fusion) and cross-encoder reranking
- Answer checks: faithfulness, hallucination rate and answer relevance, sentence by sentence
- A test of the checker itself, on human-labelled claims
- Runs on a 2-core CPU with ONNX Runtime. No GPU, no PyTorch, no API key

This is a research and learning project on public data. It is not a medical device and must not be used for clinical decisions.

## Results

Raw numbers are in [`results/`](results/).

![Left: retrieval nDCG@10 by method, hybrid is best and reranking lowers it. Right: share of unsupported claims each checker accepts, NLI accepts fewer than cosine similarity.](results/summary.png)

### Retrieval

SciFact dev claims: 300 queries over 5,183 abstracts (the same queries and relevance labels as the BEIR SciFact test split).

| Method | nDCG@10 | Recall@5 | Recall@10 | Precision@5 | MRR@10 |
|---|---|---|---|---|---|
| BM25 | 0.684 | 0.749 | 0.818 | 0.162 | 0.648 |
| Dense | 0.706 | 0.764 | 0.830 | 0.169 | 0.673 |
| **Hybrid (RRF)** | **0.729** | **0.789** | **0.855** | **0.173** | **0.696** |
| Hybrid + rerank | 0.700 | 0.748 | 0.843 | 0.165 | 0.663 |

- Hybrid beats BM25 by 0.044 nDCG@10 (paired bootstrap 95% interval 0.024 to 0.064).
- Hybrid over dense alone is +0.023, with an interval that just includes zero (-0.000 to 0.046).
- **Reranking made results worse here**: -0.029 nDCG@10 against hybrid (-0.055 to -0.003). Full-precision weights gave the same picture (0.699), so int8 quantization is not the cause. A likely reason, not tested, is that an MS MARCO web-search reranker does not transfer well to scientific claims. Measure before you add a reranker.

Precision@5 looks low because most claims have only one relevant abstract, which caps it near 0.2.

### Can the hallucination check be trusted?

340 (claim, abstract) pairs from SciFact dev. A claim counts as supported only when annotators marked the abstract `SUPPORT` (138 pairs). The other pairs contradict it (71) or are on topic without evidence (131). Sentence window and threshold were chosen on 444 pairs from the train split, then applied to dev.

| Checker | Precision | Recall | F1 | AUROC | Accepts contradicting abstracts | Accepts no-evidence abstracts |
|---|---|---|---|---|---|---|
| **NLI (this toolkit)** | 0.673 | 0.746 | **0.708** | **0.840** | **29.6%** | **22.1%** |
| Cosine similarity baseline | 0.566 | 0.870 | 0.686 | 0.761 | 71.8% | 31.3% |
| Accept everything | 0.406 | 1.000 | 0.577 | - | 100% | 100% |

Similarity alone waves through most abstracts that say the **opposite** of the claim. The NLI check cuts that from 72% to 30%. It also gives up some recall, and 30% is still far too high to run without human review.

### Answer relevance

PubMedQA, first 500 questions. Can the score tell a question's own answer from the answer to the most similar other question? AUROC 0.952; the right answer scores higher in 95.8% of pairs. This is a sanity check, not a test of subtle off-topic answers.

## Quick start

Python 3.10+. The first run downloads about 300 MB of models and data.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m ragproof download
python -m ragproof ask "Does vitamin D supplementation prevent fractures?"
python -m ragproof evaluate examples/answers.jsonl
```

### Score your own system

Give `evaluate` one JSON object per line with `question`, `answer` and `contexts`. The bundled example is made up to show the output:

| Answer sentence | Verdict |
|---|---|
| Drug A lowered systolic blood pressure compared with placebo. | supported |
| No participants reported headaches. | contradicted |
| The benefit lasted for five years. | contradicted |

The third sentence should really be `unsupported`: the context says nothing about duration. Telling "contradicted" apart from "not mentioned" is a weak spot of the small NLI model.

### Generate with your own LLM

`ask` can send the retrieved passages to any OpenAI-compatible server, such as vLLM, and score what comes back:

```bash
python -m ragproof ask "..." --base-url http://localhost:8000/v1 --model YOUR_MODEL
```

The request format is tested against a local stub server. No LLM results are reported here.

## Reproduce

```bash
python -m ragproof bench all   # writes results/*.json; expect well over 30 minutes on 2 CPU cores
pip install matplotlib && python results/plot.py   # redraws the chart from those files
pip install -r requirements-dev.txt && python -m pytest -q
```

Model revisions and dataset checksums are pinned. Model outputs are cached in `.ragproof_cache.sqlite`, so an interrupted benchmark resumes where it stopped. The full-precision reranker check was a one-off run and is not part of `bench`.

## How it works

1. BM25 (Porter stemming) and dense search each return 100 candidates.
2. Reciprocal rank fusion (k=60) merges them by rank, so the two score scales never mix.
3. Optionally, a cross-encoder reorders the top 20.
4. Each answer sentence is compared with 2-sentence windows of every retrieved passage by an NLI model. Entailment >= 0.06 means supported. Otherwise contradiction >= 0.5 means contradicted, and anything else is unsupported.

## Limits

- "Hallucination" here means not backed by the retrieved context, which is different from false in the real world.
- Sentences that combine facts from several distant parts of a passage can be marked unsupported.
- SciFact claims are short, single statements. Long free-form answers will be harder.
- The NLI model was trained on general text, not biomedical text.

## Data and models

| Source | Use | License |
|---|---|---|
| [SciFact](https://github.com/allenai/scifact) claims and evidence labels | retrieval, checker test | CC BY 4.0 |
| SciFact abstracts (from S2ORC) | corpus | ODC-By 1.0 |
| [PubMedQA](https://github.com/pubmedqa/pubmedqa) | relevance check | MIT |
| [BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) | embeddings | MIT |
| [cross-encoder/ms-marco-MiniLM-L6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2) | reranking, relevance | Apache 2.0 |
| [cross-encoder/nli-deberta-v3-xsmall](https://huggingface.co/cross-encoder/nli-deberta-v3-xsmall) | faithfulness | Apache 2.0 |

SciFact paper: Wadden et al., "Fact or Fiction: Verifying Scientific Claims", EMNLP 2020. PubMedQA paper: Jin et al., EMNLP-IJCNLP 2019.

Datasets are downloaded at run time and are not stored in this repository. Code is MIT licensed.
