import re

from app.schemas.provenance import Span


def locate_span(text: str, quote: str | None) -> Span | None:
    """Find a quoted evidence string in the report: exact match first, then a
    whitespace/case tolerant match. None means the quote cannot be verified."""
    if not quote:
        return None
    q = quote.strip()
    if not q:
        return None
    i = text.find(q)
    if i >= 0:
        return Span(start=i, end=i + len(q), quote=text[i : i + len(q)])
    pattern = r"\s+".join(re.escape(p) for p in q.split())
    m = re.search(pattern, text, re.IGNORECASE)
    if m:
        return Span(start=m.start(), end=m.end(), quote=text[m.start() : m.end()])
    return None
