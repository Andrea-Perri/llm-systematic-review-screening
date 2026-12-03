"""Numbers for the identification and screening boxes of a PRISMA 2020 flow diagram."""

from collections import Counter


def prisma_counts(raw_records, unique_records, screening, prefilter_removed=()):
    """``screening`` is the DataFrame returned by :meth:`Screener.run`."""
    removed = screening[screening.decision == "REMOVE"]
    by_round = removed.decided_in.value_counts().to_dict()
    return {
        "identified": dict(Counter(r.database for r in raw_records)),
        "identified_total": len(raw_records),
        "duplicates_removed": len(raw_records) - len(unique_records),
        "unique_records": len(unique_records),
        "removed_by_proximity_filter": len(prefilter_removed),
        "screened_by_llm": len(screening),
        "removed_by_llm": len(removed),
        "removed_by_llm_per_round": by_round,
        "to_human_screening": int((screening.decision == "KEEP").sum()),
    }
