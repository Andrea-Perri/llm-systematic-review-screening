"""Offline proximity filter for exports from databases without proximity operators.

Scopus (W/n) and Web of Science (NEAR/n) can require two concepts to appear within a few words
of each other; PubMed and OpenAlex cannot, so the same search returns many more off-topic
records there. :class:`ProximityFilter` applies the rule after retrieval, so that every
database is screened against the same search logic.

Term lists use database syntax: quoted phrases, plain words. A trailing plural ``s`` is
tolerated on words longer than three letters, and multi-word phrases match across spaces or
hyphens.
"""

import bisect
import re


def compile_terms(terms):
    pats = []
    for t in terms:
        words = t.strip('"').lower().split()
        pats.append(
            r"\b"
            + r"[\s\-]+".join(
                re.escape(w) + ("s?" if w.isalpha() and len(w) > 3 else "") for w in words
            )
            + r"\b"
        )
    return re.compile("|".join(pats))


def _norm(text):
    return re.sub(r"[^a-z0-9\- ]", " ", str(text).lower())


class ProximityFilter:
    """Keep a record if:

    * every block in ``required`` matches somewhere in title + abstract, and
    * some term of block ``near[0]`` falls within ``window`` words of a term of ``near[1]``,
    * and the title does not match ``exclude_title`` (e.g. reviews, editorials).

    ``blocks`` maps block names to term lists. Records with almost no abstract are judged on
    the title alone, requiring every block of ``required`` and ``near`` in the title.
    """

    def __init__(self, blocks, required=(), near=None, window=30, exclude_title=None):
        self.rx = {k: compile_terms(v) for k, v in blocks.items()}
        unknown = (set(required) | set(near or ())) - set(self.rx)
        if unknown:
            raise KeyError(f"undefined blocks: {sorted(unknown)}")
        self.required, self.near, self.window = list(required), near, window
        self.exclude = re.compile(exclude_title, re.I) if exclude_title else None

    def keep(self, title, abstract=""):
        title, abstract = str(title or ""), str(abstract or "")
        if self.exclude and self.exclude.search(title):
            return False
        if len(abstract) <= 50:
            t = _norm(title)
            return all(self.rx[b].search(t) for b in self.required + list(self.near or ()))
        text = _norm(title) + " . " + _norm(abstract)
        if not all(self.rx[b].search(text) for b in self.required):
            return False
        if not self.near:
            return True
        starts = [m.start() for m in re.finditer(r"\S+", text)]
        word = lambda m: bisect.bisect(starts, m.start())  # noqa: E731
        a = [word(m) for m in self.rx[self.near[0]].finditer(text)]
        b = sorted(word(m) for m in self.rx[self.near[1]].finditer(text))
        for p in a:
            j = bisect.bisect_left(b, p - self.window)
            if j < len(b) and b[j] <= p + self.window:
                return True
        return False

    def apply(self, records):
        """Split records into ``(kept, removed)``."""
        kept, removed = [], []
        for r in records:
            (kept if self.keep(r.title, r.abstract) else removed).append(r)
        return kept, removed
