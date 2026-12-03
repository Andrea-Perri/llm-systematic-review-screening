"""Bibliographic records: parsing of RIS (Scopus, Web of Science, most managers) and
MEDLINE/PubMed exports, and writing back to RIS (e.g. for Rayyan or Covidence)."""

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Record:
    title: str
    abstract: str = ""
    authors: list[str] = field(default_factory=list)
    year: str = ""
    journal: str = ""
    doi: str = ""
    pmid: str = ""
    issn: str = ""
    keywords: list[str] = field(default_factory=list)
    sources: list[str] = field(default_factory=list)  # export files the record was found in

    @property
    def rid(self):
        """Stable identifier, used as checkpoint key (titles alone can repeat)."""
        first = self.authors[0].lower() if self.authors else ""
        key = f"{norm_title(self.title)}|{self.doi}|{self.year}|{first}|{self.journal.lower()}"
        return hashlib.sha1(key.encode()).hexdigest()[:12]

    @property
    def database(self):
        return self.sources[0] if self.sources else ""


def norm_title(t):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", "", t.lower())).strip()


def norm_doi(d):
    return re.sub(r"^https?://(dx\.)?doi\.org/", "", d.strip().lower()) if d else ""


def _issn(value):
    m = re.search(r"(\d{4})-?(\d{3}[\dXx])", value)
    return (m.group(1) + m.group(2)).upper() if m else ""


def _clean(rec):
    rec.title = re.sub(r"\s+", " ", rec.title).strip()
    rec.abstract = re.sub(r"\s+", " ", rec.abstract).strip()
    rec.doi = norm_doi(rec.doi)
    return rec


def parse_ris(text, source=""):
    """Parse RIS text. Continuation lines of TI/AB (Web of Science wraps them) are joined."""
    records = []
    for block in re.split(r"\n\s*ER\s+-.*", text):
        rec, tag = Record(title="", sources=[source]), None
        for line in block.splitlines():
            m = re.match(r"^([A-Z][A-Z0-9])  - ?(.*)", line)
            if not m:
                if tag in ("TI", "T1", "AB", "N2") and line.strip():
                    attr = "title" if tag in ("TI", "T1") else "abstract"
                    setattr(rec, attr, getattr(rec, attr) + " " + line.strip())
                continue
            tag, val = m.group(1), m.group(2).strip()
            if tag in ("TI", "T1"):
                rec.title = val
            elif tag in ("AU", "A1"):
                rec.authors.append(val)
            elif tag in ("AB", "N2"):
                rec.abstract = val
            elif tag in ("PY", "Y1") and (y := re.match(r"\d{4}", val)):
                rec.year = y.group()
            elif tag in ("T2", "JO", "JA", "J2") and not rec.journal:
                rec.journal = val
            elif tag in ("DO", "DI"):
                rec.doi = val
            elif tag == "SN" and not rec.issn:
                rec.issn = _issn(val)
            elif tag == "KW":
                rec.keywords.append(val)
        if rec.title.strip():
            records.append(_clean(rec))
    return records


def parse_medline(text, source=""):
    """Parse PubMed 'MEDLINE' format (.txt / .nbib): 2-4 letter tags, 6-space continuations."""
    records = []
    for block in re.split(r"\n\s*\n", text):
        rec, fields = Record(title="", sources=[source]), []
        for line in block.splitlines():
            if m := re.match(r"^([A-Z]{1,4})\s*- (.*)", line):
                fields.append([m.group(1), m.group(2)])
            elif fields and line.startswith(("      ", "\t")):
                fields[-1][1] += " " + line.strip()
        for tag, val in fields:
            val = val.strip()
            if tag == "TI":
                rec.title = val
            elif tag == "FAU":
                rec.authors.append(val)
            elif tag == "AB":
                rec.abstract = val
            elif tag == "DP" and (y := re.match(r"\d{4}", val)):
                rec.year = y.group()
            elif tag == "JT" or (tag == "TA" and not rec.journal):
                rec.journal = val
            elif tag == "AID" and "[doi]" in val:
                rec.doi = val.replace("[doi]", "")
            elif tag == "PMID":
                rec.pmid = val
            elif tag == "IS" and not rec.issn:
                rec.issn = _issn(val)
            elif tag in ("MH", "OT"):
                rec.keywords.append(val.lstrip("*"))
        if rec.title:
            records.append(_clean(rec))
    return records


def read_records(paths):
    """Read every .ris / .txt / .nbib file given (files or folders); format is auto-detected."""
    files = []
    for p in map(Path, paths if isinstance(paths, (list, tuple)) else [paths]):
        files += (
            sorted(f for f in p.iterdir() if f.suffix.lower() in (".ris", ".txt", ".nbib"))
            if p.is_dir()
            else [p]
        )
    records = []
    for f in files:
        text = f.read_text(encoding="utf-8-sig", errors="replace")
        medline = re.search(r"^PMID\s*-", text[:5000], re.M)
        records += (parse_medline if medline else parse_ris)(text, source=f.name)
    return records


def to_ris(rec, note=""):
    lines = ["TY  - JOUR", *(f"AU  - {a}" for a in rec.authors), f"TI  - {rec.title}"]
    for tag, val in (
        ("PY", rec.year),
        ("T2", rec.journal),
        ("DO", rec.doi),
        ("SN", rec.issn),
        ("AB", rec.abstract),
    ):
        if val:
            lines.append(f"{tag}  - {val}")
    lines += [f"KW  - {k}" for k in rec.keywords]
    lines.append(f"N1  - Source: {' | '.join(rec.sources)}{'; ' + note if note else ''}")
    return "\n".join(lines + ["ER  -"])


def write_ris(records, path, notes=None):
    notes = notes or {}
    Path(path).write_text(
        "\n\n".join(to_ris(r, notes.get(r.rid, "")) for r in records) + "\n", encoding="utf-8"
    )
