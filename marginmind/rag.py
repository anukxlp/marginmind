"""Document search with page-level citations, and policy limit detection."""

from __future__ import annotations

import io
import re
from dataclasses import dataclass

from sklearn.feature_extraction.text import TfidfVectorizer

CHUNK_WORDS, OVERLAP = 110, 25
MIN_SCORE = 0.06
MAX_PAGES = 300


@dataclass
class Chunk:
    source: str
    page: int
    text: str
    score: float = 0.0

    @property
    def cite(self) -> str:
        return f"{self.source}, p.{self.page}"


def read_pages(name: str, data: bytes) -> list[str]:
    if name.lower().endswith(".pdf"):
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        return [(p.extract_text() or "") for p in reader.pages[:MAX_PAGES]]
    return [data.decode("utf-8", errors="replace")]


class DocumentIndex:
    def __init__(self) -> None:
        self.pages: list[Chunk] = []
        self.chunks: list[Chunk] = []
        self.warnings: list[str] = []
        self._vectorizer = None

    def add(self, name: str, data: bytes) -> None:
        try:
            pages = read_pages(name, data)
        except Exception:  # pypdf raises many different types on damaged files
            self.warnings.append(f"{name} could not be read, so it was skipped.")
            return
        found = False
        for number, text in enumerate(pages, 1):
            words = text.split()
            if not words:
                continue
            found = True
            self.pages.append(Chunk(name, number, " ".join(words)))
            for start in range(0, max(1, len(words) - OVERLAP), CHUNK_WORDS - OVERLAP):
                self.chunks.append(
                    Chunk(name, number, " ".join(words[start : start + CHUNK_WORDS])))
        if not found:
            self.warnings.append(f"{name} has no readable text. It may be a scan.")
        self._vectorizer = None

    def search(self, query: str, k: int = 3) -> list[Chunk]:
        if not self.chunks or not query.strip():
            return []
        if self._vectorizer is None:
            self._vectorizer = TfidfVectorizer(
                stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
            try:
                self._matrix = self._vectorizer.fit_transform(c.text for c in self.chunks)
            except ValueError:  # only stop words
                self._vectorizer = None
                return []
        scores = (self._matrix @ self._vectorizer.transform([query]).T).toarray().ravel()
        best = scores.argsort()[::-1][:k]
        return [Chunk(self.chunks[i].source, self.chunks[i].page, self.chunks[i].text,
                      float(scores[i])) for i in best if scores[i] >= MIN_SCORE]


@dataclass
class PolicyLimit:
    kind: str  # "max_change" or "min_margin"
    value: float
    quote: str
    cite: str


_PCT = r"(\d{1,2}(?:\.\d+)?)\s?(?:%|per\s?cent|percent)"
_CHANGE = re.compile(
    r"price\s+(?:change|move|increase|rise|adjustment)s?\b[^.]{0,60}?"
    r"(?:exceed|more than|above|over|maximum|limited to|capped at|up to)[^.%\d]{0,25}" + _PCT, re.I)
_MARGIN = re.compile(
    r"gross margin\b[^.]{0,50}?(?:at least|minimum|below|above|floor)[^.%\d]{0,25}" + _PCT, re.I)


def policy_limits(index: DocumentIndex) -> list[PolicyLimit]:
    """Find hard limits written in the documents. Callers may only use them to tighten."""
    out = []
    for page in index.pages:
        for kind, pattern in (("max_change", _CHANGE), ("min_margin", _MARGIN)):
            for m in pattern.finditer(page.text):
                value = float(m.group(1)) / 100
                if value > 0:
                    out.append(PolicyLimit(kind, value, m.group(0).strip(), page.cite))
    return out
