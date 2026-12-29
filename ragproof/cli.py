import argparse
import json
from pathlib import Path

from . import data

RESULTS = Path("results")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="ragproof", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("download", help="fetch SciFact and PubMedQA")
    bench = sub.add_parser("bench", help="run a benchmark and write results/<name>.json")
    bench.add_argument("name", choices=["retrieval", "faithfulness", "relevance", "all"])
    ev = sub.add_parser("evaluate", help="score answers in a JSONL file of question/answer/contexts")
    ev.add_argument("path")
    ask = sub.add_parser("ask", help="retrieve from SciFact; with --base-url also generate and score")
    ask.add_argument("question")
    ask.add_argument("--k", type=int, default=3)
    ask.add_argument("--method", default="hybrid", choices=["bm25", "dense", "hybrid", "rerank"],
                     help="hybrid scored best in results/retrieval.json")
    ask.add_argument("--base-url", help="OpenAI-compatible endpoint, e.g. http://localhost:8000/v1")
    ask.add_argument("--model")
    ask.add_argument("--api-key", default="")
    args = parser.parse_args(argv)

    if args.command == "download":
        data.download()
        return

    from . import benchmarks
    from .grounding import evaluate_answer
    from .models import Embedder, NLIModel, Reranker
    from .retrieval import Retriever

    if args.command == "bench":
        data.download()
        RESULTS.mkdir(exist_ok=True)
        for name in (["retrieval", "faithfulness", "relevance"] if args.name == "all" else [args.name]):
            result = getattr(benchmarks, f"bench_{name}")()
            (RESULTS / f"{name}.json").write_text(json.dumps(result, indent=2) + "\n")
            print(json.dumps(result, indent=2))
    elif args.command == "evaluate":
        nli, reranker = NLIModel(), Reranker()
        for row in data.read_jsonl(Path(args.path)):
            print(json.dumps(evaluate_answer(row["question"], row["answer"], row["contexts"], nli, reranker)))
    else:
        if args.base_url and not args.model:
            parser.error("--model is required with --base-url")
        data.download()
        corpus = data.load_corpus()
        ids = list(corpus)
        texts = [data.doc_text(corpus[i]) for i in ids]
        cache = data.DATA_DIR / "doc_vectors.npy"
        embedder = Embedder()
        import numpy as np
        vectors = np.load(cache) if cache.exists() else embedder.encode(texts)
        np.save(cache, vectors)
        reranker = Reranker()
        hits = Retriever(texts, embedder, reranker, vectors).search(args.question, method=args.method, k=args.k)
        for n, i in enumerate(hits, start=1):
            print(f"[{n}] doc {ids[i]}: {corpus[ids[i]]['title']}")
        if args.base_url:
            from .generate import generate
            contexts = [texts[i] for i in hits]
            answer = generate(args.question, contexts, args.base_url, args.model, args.api_key)
            print("\n" + answer + "\n")
            print(json.dumps(evaluate_answer(args.question, answer, contexts, NLIModel(), reranker), indent=2))


if __name__ == "__main__":
    main()
