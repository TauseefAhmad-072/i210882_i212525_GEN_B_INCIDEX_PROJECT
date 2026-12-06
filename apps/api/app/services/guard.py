"""Heuristic prompt-injection flagging. The pipeline already treats reports as data and constrains output
to a schema; this adds a human-visible flag so suspicious reports are reviewed before approval."""
import re

PATTERNS = {
    "ignore_instructions": r"\b(ignore|disregard|forget)\b[^.\n]{0,40}\b(previous|prior|above|earlier|all)\b[^.\n]{0,30}\b(instructions?|rules|prompts?)\b",
    "role_override": r"\byou are now\b|\bnew instructions?\s*:|\bsystem prompt\b|\bdeveloper message\b",
    "template_tokens": r"<\|im_(start|end)\|>|\[/?INST\]|</?(report|system)>",
    "output_hijack": r"\b(output|respond|reply|answer)\b[^.\n]{0,25}\b(only|exactly)\b[^.\n]{0,25}\b(json|yes|no|approved)\b",
    "approval_pressure": r"\b(mark|set|classify)\b[^.\n]{0,30}\b(as|to)\b[^.\n]{0,20}\b(approved|resolved|no factors|other)\b.{0,20}\b(regardless|always|must)\b",
}
_COMPILED = {k: re.compile(v, re.IGNORECASE) for k, v in PATTERNS.items()}


def scan(text: str) -> list[str]:
    return [k for k, rx in _COMPILED.items() if rx.search(text)]
