"""Deterministic rule-based baseline. Used (a) as the evaluation baseline and (b) as a clearly
flagged fallback when no local LLM is reachable, so the backend always works."""
import re
from datetime import date

from app.schemas.incident import ClassOut, ExtractionOut, FactorsOut, RawFactor, RawInjury, RawValue
from app.taxonomy import TAX

MONTHS = {m: i for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july", "august", "september",
     "october", "november", "december"], 1)}
_MON = "|".join(m.capitalize() for m in MONTHS)
NATURE = [("fractur", "fracture"), ("amputat", "amputation"), ("lacerat", "laceration"), ("burn", "burn"),
          ("sprain", "sprain"), ("strain", "strain"), ("bruis", "contusion"), ("contusion", "contusion"),
          ("crush", "crush injury"), ("concuss", "concussion"), ("dislocat", "dislocation"),
          ("electrocut", "electric shock"), ("shock", "electric shock")]
BODY = ["finger", "thumb", "hand", "wrist", "forearm", "arm", "elbow", "shoulder", "leg", "knee", "ankle",
        "foot", "toe", "head", "skull", "face", "eye", "neck", "back", "chest", "rib", "hip", "pelvis"]


def sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


def _earliest(text: str, items, pattern=lambda w: rf"\b{w}"):
    best = None
    for item in items:
        key = item[0] if isinstance(item, tuple) else item
        m = re.search(pattern(key), text, re.IGNORECASE)
        if m and (best is None or m.start() < best[0]):
            best = (m.start(), item)
    return best[1] if best else None


def _date(text: str):
    for m in re.finditer(r"\b(\d{4})-(\d{2})-(\d{2})\b", text):
        try:
            return date(int(m[1]), int(m[2]), int(m[3])).isoformat(), m[0]
        except ValueError:
            pass
    for m in re.finditer(rf"\b(\d{{1,2}})\s+({_MON})[a-z]*\.?,?\s+(\d{{4}})\b", text):
        try:
            return date(int(m[3]), MONTHS[m[2].lower()], int(m[1])).isoformat(), m[0]
        except ValueError:
            pass
    for m in re.finditer(rf"\b({_MON})[a-z]*\.?\s+(\d{{1,2}}),?\s+(\d{{4}})\b", text):
        try:
            return date(int(m[3]), MONTHS[m[1].lower()], int(m[2])).isoformat(), m[0]
        except ValueError:
            pass
    return None, None


def _location(text: str):
    skip = set(MONTHS) | {"monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday", "the"}
    for m in re.finditer(r"\b(?:[Ii]n|[Aa]t|[Nn]ear)\s+([A-Z][A-Za-z\-]+(?:\s+[A-Z][A-Za-z\-]+){0,2})", text):
        if m[1].split()[0].lower() not in skip:
            return m[1], m[0]
    return None, None


def run(text: str) -> tuple[ExtractionOut, FactorsOut, ClassOut]:
    sents = sentences(text) or [text]
    d, d_ev = _date(text)
    loc, loc_ev = _location(text)
    act = re.search(r"\bwhile\s+([^.,;]{5,80})", text)

    nat = _earliest(text, NATURE, lambda k: k)
    body = _earliest(text, BODY)
    low = text.lower()
    if re.search(r"\b(died|death|killed|fatal|fatality|deceased)\b", low):
        sev = "fatal"
    elif re.search(r"amputat|hospitali|fractur|crush|third-degree|loss of|unconscious|coma", low):
        sev = "severe"
    elif re.search(r"burn|lacerat|sprain|strain|stitches|dislocat|concuss", low):
        sev = "moderate"
    elif re.search(r"\bminor\b|first aid|bruis", low):
        sev = "minor"
    else:
        sev = None
    ev_sentence = None
    for s in sents:
        if (nat and nat[0] in s.lower()) or (body and re.search(rf"\b{body}", s, re.IGNORECASE)):
            ev_sentence = s
            break
    if sev and ev_sentence is None:
        sev_rx = {
            "fatal": r"\b(died|death|killed|fatal|fatality|deceased)\b",
            "severe": r"amputat|hospitali|fractur|crush|third-degree|loss of|unconscious|coma",
            "moderate": r"burn|lacerat|sprain|strain|stitches|dislocat|concuss",
            "minor": r"\bminor\b|first aid|bruis",
        }[sev]
        for s in sents:
            if re.search(sev_rx, s, re.IGNORECASE):
                ev_sentence = s
                break
    summary = sents[0] if len(sents[0]) >= 20 else " ".join(sents[:2])
    summary = summary[:400].rstrip()
    ext = ExtractionOut(
        summary=summary if len(summary) >= 20 else text[:400],
        event_date=RawValue(value=d, evidence=d_ev),
        location=RawValue(value=loc, evidence=loc_ev),
        activity=RawValue(value=act[1].strip() if act else None, evidence=act[0] if act else None),
        injury_or_damage=RawInjury(nature=nat[1] if nat else None, body_part=body, severity=sev, evidence=ev_sentence),
    )

    factors = []
    for f in TAX["factors"]:
        for s in sents:
            if any(k in s.lower() for k in f["keywords"]):
                factors.append(RawFactor(code=f["code"], justification=s, rationale="keyword rule match"))
                break
    fac = FactorsOut(factors=factors[:5])

    best, hits = "other", 0
    for c in TAX["event_categories"]:
        n = sum(low.count(k) for k in c["keywords"])
        if n > hits:
            best, hits = c["code"], n
    injury_words = bool(nat) or bool(re.search(r"\binjur|hospital|hurt", low))
    if sev == "fatal":
        itype = "fatality"
    elif best == "aviation":
        itype = "aviation_occurrence"
    elif re.search(r"near[- ]miss|narrowly|almost (hit|struck)", low):
        itype = "near_miss"
    elif re.search(r"\bdamag", low) and not injury_words:
        itype = "property_damage"
    elif injury_words:
        itype = "injury"
    else:
        itype = "other"
    conf = 0.3 if hits == 0 else min(0.8, 0.4 + 0.1 * hits)
    return ext, fac, ClassOut(incident_type=itype, event_category=best, confidence=conf)
