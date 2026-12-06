"""Deterministic verbatim substring span locator and verifier."""
import re

from app.schemas.provenance import Span


def verify_span(text: str, span: Span | None) -> bool:
    """Return True iff span points to an exact verbatim slice of text."""
    if span is None:
        return False
    if span.start < 0 or span.end > len(text) or span.end <= span.start:
        return False
    return text[span.start : span.end] == span.quote


def locate_span(text: str, quote: str | None) -> Span | None:
    """Find a quoted evidence string in the report: exact match first, then a
    whitespace/case tolerant match. None means the quote cannot be verified."""
    if not text or not quote:
        return None
    q = quote.strip()
    if not q:
        return None
    i = text.find(q)
    if i >= 0:
        span = Span(start=i, end=i + len(q), quote=text[i : i + len(q)])
        return span if verify_span(text, span) else None
    pattern = r"\s+".join(re.escape(p) for p in q.split())
    m = re.search(pattern, text, re.IGNORECASE)
    if m:
        span = Span(start=m.start(), end=m.end(), quote=text[m.start() : m.end()])
        return span if verify_span(text, span) else None
    return None
