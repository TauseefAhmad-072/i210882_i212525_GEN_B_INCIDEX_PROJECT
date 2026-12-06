"""Single source of truth: enums are generated from data/taxonomy_v1.yaml."""
from enum import Enum
from pathlib import Path

import yaml

TAXONOMY_PATH = Path(__file__).parent / "data" / "taxonomy_v1.yaml"
TAX = yaml.safe_load(TAXONOMY_PATH.read_text(encoding="utf-8"))
VERSION: str = TAX["version"]


def _enum(name: str, codes: list[str]):
    return Enum(name, {c: c for c in codes}, type=str)


IncidentType = _enum("IncidentType", [x["code"] for x in TAX["incident_types"]])
EventCategory = _enum("EventCategory", [x["code"] for x in TAX["event_categories"]])
FactorCode = _enum("FactorCode", [x["code"] for x in TAX["factors"]])
Severity = _enum("Severity", TAX["severities"])
