"""LLM backends and parsing of screening answers.

A model is anything callable as ``model(system, prompt) -> str``. :class:`OllamaModel` talks
to a local `Ollama <https://ollama.com>`_ server, so titles and abstracts never leave the
machine; tests use plain Python functions.
"""

import json
import re
import time
from dataclasses import dataclass, field


@dataclass
class OllamaModel:
    name: str  # Ollama tag, e.g. "qwen3:14b"
    label: str = ""
    url: str = "http://localhost:11434"
    temperature: float = 0.1
    workers: int = 4  # parallel requests; set OLLAMA_NUM_PARALLEL on the server to match
    seed: int = 42
    timeout: float = 150
    options: dict = field(default_factory=dict)

    def __post_init__(self):
        self.label = self.label or self.name

    def __call__(self, system, prompt, retries=3):
        import requests

        body = {
            "model": self.name,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            "stream": False,
            "think": False,  # reasoning models: answer directly, the JSON is all we need
            "format": "json",
            "options": {
                "temperature": self.temperature,
                "seed": self.seed,
                "num_predict": 200,
                "num_ctx": 4096,
                **self.options,
            },
            "keep_alive": "10m",
        }
        for attempt in range(retries):
            try:
                r = requests.post(f"{self.url}/api/chat", json=body, timeout=self.timeout)
                if r.status_code == 200:
                    return r.json().get("message", {}).get("content", "")
            except requests.RequestException:
                pass
            if attempt < retries - 1:
                time.sleep(2**attempt)
        return ""


def parse_decision(text, criteria_keys=()):
    """Return ``(decision, reason)`` with decision KEEP, REMOVE or RETRY (unparseable).

    Order: the JSON object; else a line containing only one of KEEP / REMOVE (read bottom-up);
    else the criteria answers (any NO -> REMOVE).
    """
    if not text:
        return "RETRY", "empty response"
    m = re.search(r"\{[^{}]+\}", text)
    if m:
        try:
            obj = {str(k): str(v).upper().strip() for k, v in json.loads(m.group()).items()}
            dec = obj.get("decision", "")
            if dec in ("KEEP", "REMOVE"):
                return dec, ", ".join(f"{k}: NO" for k in criteria_keys if obj.get(k) == "NO")
        except json.JSONDecodeError:
            pass
    for line in reversed(text.strip().splitlines()):
        u = line.upper()
        keep, remove = re.search(r"\bKEEP\b", u), re.search(r"\bREMOVE\b", u)
        if keep and not remove:
            return "KEEP", ""
        if remove and not keep:
            return "REMOVE", "model answered REMOVE"
    keys = "|".join(map(re.escape, criteria_keys)) or r"\w+"
    no = re.findall(rf'"?({keys})"?\s*[:=]\s*"?NO\b', text, re.I)
    if no:
        return "REMOVE", ", ".join(f"{k}: NO" for k in no)
    return "RETRY", f"unparseable: {text.strip()[:100]}"
