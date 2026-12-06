"""Hybrid RAG service: BM25 + BAAI/bge-small-en-v1.5 fused via Reciprocal Rank Fusion (RRF)
over taxonomy_v1.yaml, safety reference docs, and labelled training cases (if present).
Deterministically returns ABSTAIN when top similarity/confidence is below threshold."""
import json
import re
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from rank_bm25 import BM25Okapi

from app.config import settings
from app.services import provenance
from app.taxonomy import TAX

_STOP = set(
    "a an the of and or to in on at by for with was were is are he she it his her they their that this from as".split()
)
SAFETY_DOCS_PATH = Path(__file__).resolve().parent.parent / "data" / "safety_docs.yaml"


def tok(s: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", s.lower()) if w not in _STOP] or ["_"]


def reciprocal_rank_fusion(
    bm25_scores: np.ndarray,
    dense_scores: np.ndarray | None,
    k_rrf: int = 60,
) -> list[tuple[int, float]]:
    """Combine BM25 and dense similarity rankings deterministically using RRF."""
    n = len(bm25_scores)
    if n == 0:
        return []
    bm25_order = sorted(range(n), key=lambda i: -float(bm25_scores[i]))
    bm25_rank = {idx: rank + 1 for rank, idx in enumerate(bm25_order)}

    dense_rank: dict[int, int] = {}
    if dense_scores is not None and len(dense_scores) == n:
        dense_order = sorted(range(n), key=lambda i: -float(dense_scores[i]))
        dense_rank = {idx: rank + 1 for rank, idx in enumerate(dense_order)}

    fused: list[tuple[int, float]] = []
    for i in range(n):
        score = 1.0 / (k_rrf + bm25_rank[i])
        if i in dense_rank:
            score += 1.0 / (k_rrf + dense_rank[i])
        fused.append((i, score))
    fused.sort(key=lambda x: -x[1])
    return fused


class Retriever:
    """Hybrid BM25 + dense BGE-small RRF retriever over taxonomy, safety docs, and training cases."""

    def __init__(self, case_index: Path | None, safety_docs_path: Path | None = SAFETY_DOCS_PATH):
        self.factors = [(f["code"], f["definition"]) for f in TAX["factors"]]
        self._factor_texts = [
            f"{f['code']} {f['definition']} {' '.join(f.get('keywords', []))}" for f in TAX["factors"]
        ]
        self._fb = BM25Okapi([tok(t) for t in self._factor_texts])

        # Build unified knowledge corpus from taxonomy_v1.yaml + safety_docs.yaml + train_index.jsonl
        self.docs: list[dict[str, Any]] = []
        for it in TAX["incident_types"]:
            self.docs.append({
                "id": f"taxonomy:incident_type:{it['code']}",
                "source": "taxonomy",
                "kind": "incident_type",
                "code": it["code"],
                "text": f"{it['code']}: {it['definition']}",
                "is_generic": it["code"] == "other",
            })
        for ec in TAX["event_categories"]:
            kw = " ".join(ec.get("keywords", []))
            self.docs.append({
                "id": f"taxonomy:event_category:{ec['code']}",
                "source": "taxonomy",
                "kind": "event_category",
                "code": ec["code"],
                "text": f"{ec['code']}: {ec['definition']} {kw}".strip(),
                "is_generic": ec["code"] == "other",
            })
        for fc in TAX["factors"]:
            kw = " ".join(fc.get("keywords", []))
            self.docs.append({
                "id": f"taxonomy:factor:{fc['code']}",
                "source": "taxonomy",
                "kind": "factor",
                "code": fc["code"],
                "text": f"{fc['code']}: {fc['definition']} {kw}".strip(),
                "is_generic": False,
            })

        if safety_docs_path and safety_docs_path.exists():
            raw_docs = yaml.safe_load(safety_docs_path.read_text(encoding="utf-8")) or {}
            for d in raw_docs.get("docs", []):
                self.docs.append({
                    "id": d["id"],
                    "source": "safety_doc",
                    "kind": "safety_doc",
                    "code": d.get("event_category", d["id"]),
                    "domain": d.get("domain"),
                    "text": f"{d.get('title', '')}. {d.get('text', '')}".strip(),
                    "is_generic": False,
                })

        self.cases: list[dict] = []
        self._cb = None
        if case_index and case_index.exists():
            with case_index.open(encoding="utf-8") as fh:
                self.cases = [json.loads(line) for line in fh if line.strip()]
            if self.cases:
                self._cb = BM25Okapi([tok(c["text"]) for c in self.cases])
                for c in self.cases[:2000]:
                    self.docs.append({
                        "id": str(c.get("id", "")),
                        "source": "incident_case",
                        "kind": "case",
                        "code": c.get("event_category", "other"),
                        "text": c["text"],
                        "is_generic": c.get("event_category") == "other",
                    })

        self._dbm25 = BM25Okapi([tok(d["text"]) for d in self.docs]) if self.docs else None

        # Lazy dense state
        self._embedder = None
        self._embedder_failed = False
        self._doc_vecs: np.ndarray | None = None
        self._factor_vecs: np.ndarray | None = None
        self._case_vecs: np.ndarray | None = None

    def _get_embedder(self):
        if self._embedder is not None:
            return self._embedder
        if self._embedder_failed:
            return None
        t0 = time.perf_counter()
        try:
            from sentence_transformers import SentenceTransformer

            self._embedder = SentenceTransformer(settings.embedding_model)
            provenance.log_ai_call(
                component="embedding",
                model_name=settings.embedding_model,
                latency_ms=int((time.perf_counter() - t0) * 1000),
                status="ok",
                error=None,
                case_id="system",
                prompt_version="embedding-init-v1",
                cost_usd=0.0,
            )
            return self._embedder
        except Exception as e:  # noqa: BLE001
            self._embedder_failed = True
            provenance.log_ai_call(
                component="embedding",
                model_name=settings.embedding_model,
                latency_ms=int((time.perf_counter() - t0) * 1000),
                status="error",
                error=str(e),
                case_id="system",
                prompt_version="embedding-init-v1",
                cost_usd=0.0,
            )
            return None

    def _encode(self, texts: list[str], *, case_id: str | None = None, prompt_version: str = "embedding-v1") -> np.ndarray | None:
        model = self._get_embedder()
        if model is None or not texts:
            return None
        t0 = time.perf_counter()
        try:
            vecs = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
            arr = np.asarray(vecs, dtype=np.float32)
            provenance.log_ai_call(
                component="embedding",
                model_name=settings.embedding_model,
                latency_ms=int((time.perf_counter() - t0) * 1000),
                status="ok",
                error=None,
                case_id=case_id,
                prompt_version=prompt_version,
                cost_usd=0.0,
            )
            return arr
        except Exception as e:  # noqa: BLE001
            provenance.log_ai_call(
                component="embedding",
                model_name=settings.embedding_model,
                latency_ms=int((time.perf_counter() - t0) * 1000),
                status="error",
                error=str(e),
                case_id=case_id,
                prompt_version=prompt_version,
                cost_usd=0.0,
            )
            return None

    def _ensure_doc_vecs(self) -> np.ndarray | None:
        if self._doc_vecs is None and self.docs:
            self._doc_vecs = self._encode(
                [d["text"] for d in self.docs], case_id="system", prompt_version="corpus-index-v1"
            )
        return self._doc_vecs

    def _ensure_factor_vecs(self) -> np.ndarray | None:
        if self._factor_vecs is None and self._factor_texts:
            self._factor_vecs = self._encode(
                self._factor_texts, case_id="system", prompt_version="factors-index-v1"
            )
        return self._factor_vecs

    def _ensure_case_vecs(self) -> np.ndarray | None:
        if self._case_vecs is None and self.cases:
            self._case_vecs = self._encode(
                [c["text"] for c in self.cases[:2000]], case_id="system", prompt_version="cases-index-v1"
            )
        return self._case_vecs

    def type_defs(self):
        return [(x["code"], x["definition"]) for x in TAX["incident_types"]]

    def category_defs(self):
        return [(x["code"], x["definition"]) for x in TAX["event_categories"]]

    def factor_defs(self, text: str, k: int = 6, case_id: str | None = None):
        bm25_scores = np.asarray(self._fb.get_scores(tok(text)), dtype=np.float32)
        dense_scores = None
        fvecs = self._ensure_factor_vecs()
        if fvecs is not None:
            qvec = self._encode([text], case_id=case_id, prompt_version="factor-query-v1")
            if qvec is not None:
                dense_scores = (qvec @ fvecs.T)[0]
        fused = reciprocal_rank_fusion(bm25_scores, dense_scores)
        return [self.factors[i] for i, _ in fused[:k]]

    def neighbours(self, text: str, k: int = 3, exclude_id: str | None = None, case_id: str | None = None) -> list[dict]:
        if self._cb is None:
            return []
        bm25_scores = np.asarray(self._cb.get_scores(tok(text)), dtype=np.float32)
        dense_scores = None
        cvecs = self._ensure_case_vecs()
        if cvecs is not None:
            qvec = self._encode([text], case_id=case_id, prompt_version="neighbour-query-v1")
            if qvec is not None and len(cvecs) == len(self.cases):
                dense_scores = (qvec @ cvecs.T)[0]
        fused = reciprocal_rank_fusion(bm25_scores, dense_scores)
        out = []
        for i, _ in fused:
            if exclude_id is not None and self.cases[i].get("id") == exclude_id:
                continue
            out.append(self.cases[i])
            if len(out) == k:
                break
        return out

    def search_hybrid(self, text: str, k: int = 5, case_id: str | None = None) -> list[dict]:
        """Hybrid BM25 + BAAI/bge-small-en-v1.5 search fused via RRF."""
        if not self.docs or self._dbm25 is None:
            return []
        bm25_scores = np.asarray(self._dbm25.get_scores(tok(text)), dtype=np.float32)
        dense_scores = None
        dvecs = self._ensure_doc_vecs()
        if dvecs is not None:
            qvec = self._encode([text], case_id=case_id, prompt_version="hybrid-query-v1")
            if qvec is not None:
                dense_scores = (qvec @ dvecs.T)[0]
        fused = reciprocal_rank_fusion(bm25_scores, dense_scores)
        results: list[dict] = []
        for idx, rrf_score in fused[:k]:
            doc = self.docs[idx]
            results.append({
                "id": doc["id"],
                "source": doc["source"],
                "kind": doc["kind"],
                "code": doc["code"],
                "is_generic": doc.get("is_generic", False),
                "rrf_score": round(float(rrf_score), 6),
                "bm25_score": round(float(bm25_scores[idx]), 4),
                "dense_similarity": round(float(dense_scores[idx]), 4) if dense_scores is not None else None,
                "text": doc["text"][:300],
            })
        return results

    def retrieve(
        self,
        text: str,
        k: int = 5,
        case_id: str | None = None,
        similarity_threshold: float | None = None,
    ) -> dict[str, Any]:
        """Hybrid RAG retrieval with deterministic ABSTAIN gate when similarity is below threshold."""
        threshold = (
            settings.retrieval_similarity_threshold
            if similarity_threshold is None
            else float(similarity_threshold)
        )
        hits = self.search_hybrid(text, k=max(k, len(self.docs)), case_id=case_id)
        domain_hits = [
            h for h in hits
            if not h.get("is_generic") and h.get("kind") in {"event_category", "safety_doc", "case"}
        ]
        candidates = domain_hits or [h for h in hits if not h.get("is_generic")] or hits

        top_rrf = max((h["rrf_score"] for h in candidates), default=0.0)
        sims = [h["dense_similarity"] for h in candidates if h["dense_similarity"] is not None]
        top_similarity = max(sims) if sims else None
        top_bm25 = max((h["bm25_score"] for h in candidates), default=0.0)

        abstain = False
        reason = None
        if top_similarity is not None:
            if top_similarity < threshold:
                abstain = True
                reason = (
                    f"Top hybrid retrieval similarity {top_similarity:.3f} "
                    f"is below threshold {threshold:.2f}; abstaining to human review"
                )
        elif top_bm25 <= 0.0:
            abstain = True
            reason = "No keyword or semantic match found in safety taxonomy/docs; abstaining to human review"

        return {
            "decision": "ABSTAIN" if abstain else "PROCEED",
            "top_similarity": round(top_similarity, 4) if top_similarity is not None else None,
            "top_rrf": round(top_rrf, 6),
            "threshold": threshold,
            "abstention_reason": reason,
            "results": hits[:k],
        }


@lru_cache(maxsize=1)
def get_retriever() -> Retriever:
    return Retriever(settings.case_index)
