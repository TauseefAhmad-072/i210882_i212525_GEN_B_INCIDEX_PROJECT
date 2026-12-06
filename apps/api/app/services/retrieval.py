import json
import re
from functools import lru_cache
from pathlib import Path

from rank_bm25 import BM25Okapi

from app.config import settings
from app.taxonomy import TAX

_STOP = set("a an the of and or to in on at by for with was were is are he she it his her they their that this from as".split())


def tok(s: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", s.lower()) if w not in _STOP] or ["_"]


class Retriever:
    """BM25 retrieval over taxonomy factor definitions and (if present) labelled training cases."""

    def __init__(self, case_index: Path | None):
        self.factors = [(f["code"], f["definition"]) for f in TAX["factors"]]
        self._fb = BM25Okapi([tok(f"{f['code']} {f['definition']} {' '.join(f['keywords'])}") for f in TAX["factors"]])
        self.cases: list[dict] = []
        self._cb = None
        if case_index and case_index.exists():
            with case_index.open(encoding="utf-8") as fh:
                self.cases = [json.loads(line) for line in fh if line.strip()]
            if self.cases:
                self._cb = BM25Okapi([tok(c["text"]) for c in self.cases])

    def type_defs(self):
        return [(x["code"], x["definition"]) for x in TAX["incident_types"]]

    def category_defs(self):
        return [(x["code"], x["definition"]) for x in TAX["event_categories"]]

    def factor_defs(self, text: str, k: int = 6):
        scores = self._fb.get_scores(tok(text))
        order = sorted(range(len(scores)), key=lambda i: -scores[i])[:k]
        return [self.factors[i] for i in order]

    def neighbours(self, text: str, k: int = 3, exclude_id: str | None = None) -> list[dict]:
        if self._cb is None:
            return []
        scores = self._cb.get_scores(tok(text))
        out = []
        for i in sorted(range(len(scores)), key=lambda i: -scores[i]):
            if exclude_id is not None and self.cases[i].get("id") == exclude_id:
                continue
            out.append(self.cases[i])
            if len(out) == k:
                break
        return out


@lru_cache(maxsize=1)
def get_retriever() -> Retriever:
    return Retriever(settings.case_index)
