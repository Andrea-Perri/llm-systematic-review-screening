"""Command line: ``llmscreen protocol.toml exports/ -o output/``.

Reads every export, de-duplicates, optionally applies the proximity filter, screens with the
models listed in the protocol file and writes:

* ``to_screen.ris``         records kept, ready for Rayyan / Covidence
* ``removed.ris``           records removed, with the reason in the note field
* ``screening.csv``         one row per record: final decision, round, every vote and reason
* ``audit_trail.xlsx``      every vote, reason and raw model answer, one sheet per round
* ``dedup_log.csv``, ``dedup_near_misses.csv``, ``proximity_removed.csv``
* ``prisma.json``           numbers for the PRISMA flow diagram
"""

import argparse
import fnmatch
import json
from pathlib import Path

import pandas as pd

from . import OllamaModel, Protocol, ProximityFilter, Screener, deduplicate, prisma_counts
from .protocol import tomllib
from .records import read_records, write_ris


def main(argv=None):
    ap = argparse.ArgumentParser(prog="llmscreen", description=__doc__.split("\n")[0])
    ap.add_argument("protocol", help="TOML file with review, criteria and models")
    ap.add_argument("inputs", nargs="+", help="export files or folders (.ris, .txt, .nbib)")
    ap.add_argument("-o", "--out", default="output")
    ap.add_argument("--threshold", type=float, default=75, help="composite de-duplication score")
    ap.add_argument("--no-precision", action="store_true", help="skip the precision round")
    args = ap.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(args.protocol, "rb") as f:
        cfg = tomllib.load(f)
    protocol = Protocol.from_toml(args.protocol)
    url = cfg.get("ollama", {}).get("url", "http://localhost:11434")
    models = [OllamaModel(url=url, **m) for m in cfg["models"]]

    raw = read_records(args.inputs)
    print(f"read {len(raw)} records from {len({r.database for r in raw})} files")
    unique, log, near = deduplicate(raw, threshold=args.threshold)
    log.to_csv(out / "dedup_log.csv", index=False)
    near.to_csv(out / "dedup_near_misses.csv", index=False)
    print(f"{len(unique)} unique records after de-duplication ({len(near)} near misses to check)")

    to_screen, filtered = unique, []
    if "prefilter" in cfg:
        pf = dict(cfg["prefilter"])
        patterns = pf.pop("sources", ["*"])
        flt = ProximityFilter(**pf)
        to_screen = []
        for r in unique:
            applies = any(fnmatch.fnmatch(s, p) for s in r.sources for p in patterns)
            # a record also found in a database with proximity operators is never filtered
            if applies and len(r.sources) == 1 and not flt.keep(r.title, r.abstract):
                filtered.append(r)
            else:
                to_screen.append(r)
        pd.DataFrame([{"title": r.title, "source": r.database} for r in filtered]).to_csv(
            out / "proximity_removed.csv", index=False
        )
        print(f"proximity filter removed {len(filtered)} records")

    screener = Screener(protocol, models, checkpoint_dir=out / "checkpoints")
    result = screener.run(to_screen, precision=not args.no_precision)
    result.to_csv(out / "screening.csv", index=False)
    screener.audit_trail(out / "audit_trail.xlsx")

    decision = dict(zip(result.rid, result.decision, strict=True))
    where = dict(zip(result.rid, result.decided_in, strict=True))
    write_ris([r for r in to_screen if decision[r.rid] == "KEEP"], out / "to_screen.ris")
    write_ris(
        [r for r in to_screen if decision[r.rid] == "REMOVE"],
        out / "removed.ris",
        notes={rid: f"LLM screening: removed in {w}" for rid, w in where.items()},
    )
    counts = prisma_counts(raw, unique, result, filtered)
    (out / "prisma.json").write_text(json.dumps(counts, indent=2))
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
