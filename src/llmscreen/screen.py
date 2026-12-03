"""Multi-model title/abstract screening with Delphi-style deliberation.

Round 1  every model screens every record against the eligibility criteria.
         Unanimous KEEP or REMOVE is final; split votes go to round 2.
Round 2  split records are screened again; each model sees all votes and reasons of round 1.
Round 3  records still split are screened a last time with the full vote history; records
         still split after it get ``protocol.unresolved`` (REMOVE by default).
Round 4  optional precision round: every kept record is screened against stricter criteria
         and removed only if the models agree unanimously (conservative by design).

Design after the multi-LLM collaboration of Akinseloyin, Jiang and Palade, Biology Methods
and Protocols 2026 (doi:10.1093/biomethods/bpag006). The pipeline reduces the
workload of human screening; it does not replace it: kept records go to human reviewers, and
every vote and reason is written to the audit trail so removed records can be checked.

Every vote is checkpointed (one JSON file per round and model), so an interrupted run resumes
where it stopped.
"""

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from .llm import parse_decision

ROUNDS = ("round1", "round2", "round3", "round4")


def _fields(rec):
    return {
        "title": rec.title,
        "abstract": rec.abstract[:3000] or "[NO ABSTRACT]",
        "authors": "; ".join(rec.authors[:5]) or "[N/A]",
        "year": rec.year or "[N/A]",
        "journal": rec.journal or "[N/A]",
        "keywords": "; ".join(rec.keywords[:10]) or "[N/A]",
    }


class Screener:
    def __init__(self, protocol, models, checkpoint_dir="checkpoints", progress=True):
        if len({m.label for m in models}) != len(models):
            raise ValueError("model labels must be unique")
        self.protocol, self.models, self.progress = protocol, models, progress
        self.ckpt_dir = Path(checkpoint_dir)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.votes = {r: {m.label: self._load(r, m.label) for m in models} for r in ROUNDS}

    # ---------- checkpoints ----------
    def _path(self, rnd, label):
        return self.ckpt_dir / f"{rnd}_{label.replace(' ', '_').replace(':', '_')}.json"

    def _load(self, rnd, label):
        p = self._path(rnd, label)
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}

    def _save(self, rnd, label):
        self._path(rnd, label).write_text(
            json.dumps(self.votes[rnd][label], ensure_ascii=False), encoding="utf-8"
        )

    # ---------- one vote ----------
    def _vote(self, model, prompt, article, keys):
        raw = model(self.protocol.system, prompt)
        dec, reason = parse_decision(raw, keys)
        if dec == "RETRY":
            raw = model(self.protocol.system, self.protocol.fallback_prompt(article))
            dec, reason = parse_decision(raw)
            if dec == "RETRY":  # keep when in doubt: a human will see it
                dec, reason = "KEEP", "unparseable twice, kept by default"
            else:
                reason = f"short-prompt retry: {reason}"
        return {"decision": dec, "reason": reason, "raw": raw}

    def _run_round(self, rnd, records, build_prompt, keys):
        for model in self.models:
            done = self.votes[rnd][model.label]
            todo = [r for r in records if r.rid not in done]
            if not todo:
                continue
            workers = getattr(model, "workers", 1)
            with ThreadPoolExecutor(max_workers=workers) as ex:
                futs = {
                    ex.submit(self._vote, model, build_prompt(r), _fields(r), keys): r for r in todo
                }
                it = as_completed(futs)
                if self.progress:
                    from tqdm.auto import tqdm

                    it = tqdm(it, total=len(todo), desc=f"{rnd} {model.label}")
                for n, fut in enumerate(it, 1):
                    done[futs[fut].rid] = {"title": futs[fut].title, **fut.result()}
                    if n % 20 == 0:
                        self._save(rnd, model.label)
            self._save(rnd, model.label)

    def _tally(self, rnd, rec):
        decisions = [self.votes[rnd][m.label][rec.rid]["decision"] for m in self.models]
        n_remove = decisions.count("REMOVE")
        if n_remove == 0:
            return "KEEP"
        return "REMOVE" if n_remove == len(decisions) else "SPLIT"

    def _history(self, rec, rounds):
        return [
            (
                f"Round {r[-1]} votes",
                {
                    m.label: (
                        self.votes[r][m.label][rec.rid]["decision"],
                        self.votes[r][m.label][rec.rid]["reason"],
                    )
                    for m in self.models
                },
            )
            for r in rounds
        ]

    # ---------- full pipeline ----------
    def run(self, records, precision=True):
        """Screen ``records``; return a DataFrame with one row per record, in input order."""
        p, keys = self.protocol, self.protocol.keys
        if len({r.rid for r in records}) != len(records):
            raise ValueError("records with identical identifiers: de-duplicate first")
        status, decided_in = {}, {}

        def build(rec, previous_rounds):
            if not previous_rounds:
                return p.screening_prompt(_fields(rec))
            return p.deliberation_prompt(_fields(rec), self._history(rec, previous_rounds))

        pending = list(records)
        for i, rnd in enumerate(ROUNDS[:3]):
            if not pending:
                break
            self._run_round(rnd, pending, lambda r, prev=ROUNDS[:i]: build(r, prev), keys)
            split = []
            for r in pending:
                t = self._tally(rnd, r)
                if t == "SPLIT":
                    split.append(r)
                else:
                    status[r.rid], decided_in[r.rid] = t, rnd
            pending = split
        for r in pending:
            status[r.rid], decided_in[r.rid] = p.unresolved, "unresolved after round3"

        if precision and p.precision_criteria:
            kept = [r for r in records if status[r.rid] == "KEEP"]
            pkeys = [c.key for c in p.precision_criteria]
            self._run_round("round4", kept, lambda r: p.precision_prompt(_fields(r)), pkeys)
            for r in kept:
                if self._tally("round4", r) == "REMOVE":
                    status[r.rid], decided_in[r.rid] = "REMOVE", "round4"

        rows = []
        for r in records:
            row = {
                "rid": r.rid,
                "title": r.title,
                "year": r.year,
                "doi": r.doi,
                "sources": " | ".join(r.sources),
                "decision": status[r.rid],
                "decided_in": decided_in[r.rid],
            }
            for rnd in ROUNDS:
                for m in self.models:
                    v = self.votes[rnd][m.label].get(r.rid)
                    if v:
                        row[f"{rnd}:{m.label}"] = v["decision"]
                        row[f"{rnd}:{m.label}:reason"] = v["reason"]
            rows.append(row)
        return pd.DataFrame(rows)

    def audit_trail(self, path):
        """Excel workbook, one sheet per round: every vote, reason and raw answer."""
        with pd.ExcelWriter(path, engine="openpyxl") as xl:
            for rnd in ROUNDS:
                rows = {}
                for m in self.models:
                    for rid, v in self.votes[rnd][m.label].items():
                        row = rows.setdefault(rid, {"rid": rid, "title": v["title"]})
                        row[m.label] = v["decision"]
                        row[f"{m.label} reason"] = v["reason"]
                        row[f"{m.label} raw"] = v["raw"]
                if rows:
                    pd.DataFrame(rows.values()).to_excel(xl, sheet_name=rnd, index=False)
