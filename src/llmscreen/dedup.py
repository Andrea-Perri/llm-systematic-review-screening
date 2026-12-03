"""Cross-database de-duplication with an auditable log.

Steps, each logged:

0. **internal duplicates**: same DOI and near-identical title inside one database export
   (databases occasionally index a paper twice; book chapters can share a DOI, so the title
   is checked too);
1. **exact DOI**, 2. **exact PMID** across databases;
3. **composite score** (0-100) for records without matching identifiers: title similarity
   (35 points), abstract (25), first author (15), year (15) and journal ISSN (10). Pairs at
   or above ``threshold`` are merged; pairs just below it are reported as near misses for
   manual checking.

Two records from the same database are never merged in steps 1-3. When two records are
merged, the more complete one is kept and gaps are filled from the other.
"""

import re

import pandas as pd
from rapidfuzz import fuzz

from .records import norm_title


def _first_author(rec):
    return (
        re.sub(r"[^a-z]", "", re.split(r"[,;]", rec.authors[0])[0].lower()) if rec.authors else ""
    )


def _completeness(rec):
    avg_author = sum(map(len, rec.authors)) / len(rec.authors) if rec.authors else 0
    return (
        len(rec.abstract) / 100
        + 2 * len(rec.authors)
        + 1.5 * len(rec.keywords)
        + 5 * bool(rec.doi)
        + 3 * bool(rec.journal)
        + 2 * bool(rec.year)
        + avg_author / 5
    )


def _merge(keep, other):
    """Fill the kept record with anything the duplicate has and it lacks."""
    if len(other.abstract) > len(keep.abstract):
        keep.abstract = other.abstract
    for attr in ("doi", "pmid", "issn", "year"):
        if not getattr(keep, attr):
            setattr(keep, attr, getattr(other, attr))
    if len(other.journal) > len(keep.journal):
        keep.journal = other.journal
    if len(other.keywords) > len(keep.keywords):
        keep.keywords = other.keywords
    if not keep.authors:
        keep.authors = other.authors
    keep.sources += [s for s in other.sources if s not in keep.sources]


def _keep_best(a, b):
    """Return the record to keep after merging the other into it (the kept one keeps its sources first)."""
    keep, drop = (b, a) if _completeness(b) > _completeness(a) else (a, b)
    _merge(keep, drop)
    return keep


def composite_similarity(a, b):
    """Similarity score 0-100 between two records, and the per-field details."""
    if a.doi and b.doi:
        return (100.0 if a.doi == b.doi else 0.0), {"doi": a.doi == b.doi}
    if a.pmid and b.pmid:
        return (100.0 if a.pmid == b.pmid else 0.0), {"pmid": a.pmid == b.pmid}
    ta, tb = norm_title(a.title), norm_title(b.title)
    title = fuzz.ratio(ta, tb)
    score, details = title * 0.35, {"title": round(title)}
    if title < 60:  # different titles: the other fields cannot rescue the pair
        return score, details
    aa, ab = (re.sub(r"[^a-z0-9\s]", "", r.abstract.lower()[:1500]) for r in (a, b))
    if len(aa) > 100 and len(ab) > 100:
        s = fuzz.ratio(aa, ab)
        score += s * 0.25
        details["abstract"] = round(s)
    fa, fb = _first_author(a), _first_author(b)
    if fa and fb:
        s = fuzz.ratio(fa, fb)
        score += s * 0.15
        details["author"] = round(s)
    if a.year and b.year:
        score += 15 * (a.year == b.year)
        details["year"] = a.year == b.year
    if a.issn and b.issn:
        score += 10 * (a.issn == b.issn)
        details["issn"] = a.issn == b.issn
    return score, details


def deduplicate(records, threshold=75, near_miss_margin=15):
    """Return ``(unique_records, log, near_misses)``; the last two are DataFrames."""
    log, near = [], []

    def note(step, kept, removed, score, details):
        log.append(
            {
                "step": step,
                "kept": kept.title[:100],
                "removed": removed.title[:100],
                "score": round(score, 1),
                "details": str(details),
                "kept_source": kept.database,
                "removed_source": removed.database,
            }
        )

    # step 0: internal duplicates
    out, seen = [], {}
    for r in records:
        key = (r.database, r.doi)
        if r.doi and key in seen:
            i = seen[key]
            sim = fuzz.ratio(norm_title(r.title), norm_title(out[i].title))
            if sim >= 85:
                out[i] = _keep_best(out[i], r)
                note("internal", out[i], r, 100, f"same database and DOI, title {sim:.0f}%")
                continue
        elif r.doi:
            seen[key] = len(out)
        out.append(r)

    # steps 1-2: exact identifiers across databases
    for step, attr in (("doi", "doi"), ("pmid", "pmid")):
        unique, index = [], {}
        for r in out:
            v = getattr(r, attr)
            i = index.get(v)
            if v and i is not None and unique[i].database != r.database:
                unique[i] = _keep_best(unique[i], r)
                note(step, unique[i], r, 100, f"{attr} {v}")
                continue
            if v and i is None:
                index[v] = len(unique)
            unique.append(r)
        out = unique

    # step 3: composite score
    unique = []
    for r in out:
        best, best_i, best_d = 0.0, -1, {}
        lr = len(norm_title(r.title))
        for i, u in enumerate(unique):
            lu = len(norm_title(u.title))
            if u.database == r.database or abs(lr - lu) > 0.5 * max(lr, lu):
                continue
            s, d = composite_similarity(r, u)
            if s > best:
                best, best_i, best_d = s, i, d
        if best >= threshold:
            unique[best_i] = _keep_best(unique[best_i], r)
            note("composite", unique[best_i], r, best, best_d)
            continue
        if best >= threshold - near_miss_margin:
            near.append(
                {
                    "record": r.title[:100],
                    "candidate": unique[best_i].title[:100],
                    "score": round(best, 1),
                    "details": str(best_d),
                    "source": r.database,
                    "candidate_source": unique[best_i].database,
                }
            )
        unique.append(r)

    return unique, pd.DataFrame(log), pd.DataFrame(near)
