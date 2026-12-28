"""Checks that an AI-written text only uses numbers and sources it was given."""

from __future__ import annotations

import re

_CITE = re.compile(r"\[([A-Z]\d+(?:\s*,\s*[A-Z]\d+)*)\]")
_NUM = re.compile(r"(?<![A-Za-z\d.])\d[\d,]*(?:\.\d+)?")


def strip_links(text: str) -> str:
    """Remove links and images, so a planted instruction can't send data to a web address."""
    text = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"<[^>\n]{1,300}>", "", text)
    return re.sub(r"(?:https?://|www\.)\S+", "(link removed)", text)


def cited_ids(text: str) -> set[str]:
    return {i.strip() for group in _CITE.findall(text) for i in group.split(",")}


def numbers(text: str) -> list[float]:
    text = _CITE.sub(" ", text)
    text = re.sub(r"^\s*\d+[.)]\s", " ", text, flags=re.M)  # list numbering
    return [float(n.replace(",", "")) for n in _NUM.findall(text)]


def problems(text: str, facts: dict[str, str], also_allowed: str = "") -> list[str]:
    """Return a list of grounding problems. An empty list means the text passed."""
    known = numbers(" ".join(facts.values()) + " " + also_allowed)
    out = []
    bad = sorted({n for n in numbers(text) if not any(abs(n - k) < 1e-6 for k in known)})
    if bad:
        out.append("Numbers not found in the evidence: " + ", ".join(f"{n:g}" for n in bad))
    if unknown := cited_ids(text) - set(facts):
        out.append("Unknown evidence IDs: " + ", ".join(sorted(unknown)))
    if facts and not cited_ids(text):
        out.append("No evidence IDs are cited.")
    return out
