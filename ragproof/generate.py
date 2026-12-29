"""Optional answer generation through any OpenAI-compatible server (for example vLLM)."""
import json
import urllib.request

PROMPT = ("Answer the question using only the numbered passages. If they do not contain "
          "the answer, say so.\n\n{passages}\n\nQuestion: {question}\nAnswer:")


def generate(question: str, contexts: list, base_url: str, model: str, api_key: str = "",
             timeout: int = 120) -> str:
    passages = "\n\n".join(f"[{i}] {c}" for i, c in enumerate(contexts, start=1))
    body = {"model": model, "temperature": 0,
            "messages": [{"role": "user", "content": PROMPT.format(passages=passages, question=question)}]}
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = urllib.request.Request(base_url.rstrip("/") + "/chat/completions",
                                     data=json.dumps(body).encode(), headers=headers)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)["choices"][0]["message"]["content"].strip()
