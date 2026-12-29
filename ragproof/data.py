"""Download and load the public datasets. Nothing is vendored in this repo."""
import hashlib
import json
import tarfile
import urllib.request
from pathlib import Path

DATA_DIR = Path("data")
SCIFACT_URL = "https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz"
SCIFACT_SHA256 = "11c621288d41ac144d29b13b0f8503b3820b7d6e8b1f6ff24dff335c196d76be"
PUBMEDQA_URL = ("https://raw.githubusercontent.com/pubmedqa/pubmedqa/"
                "1cbae8e92f72f20c8d3747cbb3bf5bc53554d997/data/ori_pqal.json")
PUBMEDQA_SHA256 = "8b3276be8942ebbd77f3ddcda12c1749bf0e490045a736fd8438ee40cf37a41d"


def _fetch(url: str, path: Path, sha256: str) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading {url}")
        urllib.request.urlretrieve(url, path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != sha256:
        raise RuntimeError(f"checksum mismatch for {path}: got {digest}. Delete it and retry.")
    return path


def download(data_dir: Path = DATA_DIR) -> None:
    archive = _fetch(SCIFACT_URL, data_dir / "scifact.tar.gz", SCIFACT_SHA256)
    if not (data_dir / "scifact" / "corpus.jsonl").exists():
        with tarfile.open(archive) as tar:
            for name in ("corpus", "claims_train", "claims_dev"):
                member = tar.extractfile(f"data/{name}.jsonl")
                out = data_dir / "scifact" / f"{name}.jsonl"
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(member.read())
    _fetch(PUBMEDQA_URL, data_dir / "pubmedqa.json", PUBMEDQA_SHA256)


def read_jsonl(path: Path) -> list:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_corpus(data_dir: Path = DATA_DIR) -> dict:
    """doc_id -> {"title": str, "sentences": [str]}"""
    return {
        str(row["doc_id"]): {"title": row["title"], "sentences": [s.strip() for s in row["abstract"]]}
        for row in read_jsonl(data_dir / "scifact" / "corpus.jsonl")
    }


def doc_text(doc: dict) -> str:
    return doc["title"] + ". " + " ".join(doc["sentences"])


def load_claims(split: str, data_dir: Path = DATA_DIR) -> list:
    return read_jsonl(data_dir / "scifact" / f"claims_{split}.jsonl")


def retrieval_queries(claims: list) -> list:
    """(claim text, relevant doc ids). On dev this equals the BEIR SciFact test qrels."""
    return [(c["claim"], {str(d) for d in c["cited_doc_ids"]}) for c in claims]


def grounding_pairs(claims: list, corpus: dict) -> list:
    """One (claim, abstract, label) per cited document.

    SUPPORT    -> the abstract backs the claim
    CONTRADICT -> the abstract says the opposite
    NOINFO     -> the abstract is on topic (it was cited) but has no evidence either way
    """
    pairs = []
    for claim in claims:
        for doc_id in map(str, claim["cited_doc_ids"]):
            evidence = claim.get("evidence", {}).get(doc_id)
            label = evidence[0]["label"] if evidence else "NOINFO"
            pairs.append({"claim": claim["claim"], "doc_id": doc_id,
                          "sentences": [corpus[doc_id]["title"]] + corpus[doc_id]["sentences"],
                          "label": label})
    return pairs


def load_pubmedqa(data_dir: Path = DATA_DIR) -> list:
    raw = json.loads((data_dir / "pubmedqa.json").read_text(encoding="utf-8"))
    return [{"question": v["QUESTION"], "answer": v["LONG_ANSWER"]} for _, v in sorted(raw.items())]
