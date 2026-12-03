"""The screening logic is tested with scripted fake models: no LLM, no network."""

import json
from pathlib import Path

import pytest

from llmscreen import Protocol, Record, Screener, parse_decision, prisma_counts
from llmscreen.cli import main

EXAMPLE = Path(__file__).parents[1] / "examples" / "climate_education.toml"


class Fake:
    """A model that answers from a rule: f(prompt) -> 'KEEP' | 'REMOVE' | raw text."""

    def __init__(self, label, rule, workers=2):
        self.label, self.rule, self.workers, self.calls = label, rule, workers, 0

    def __call__(self, system, prompt):
        self.calls += 1
        ans = self.rule(prompt)
        return json.dumps({"decision": ans}) if ans in ("KEEP", "REMOVE") else ans


def recs(*titles):
    return [Record(t, abstract=f"abstract of {t}", sources=["db.ris"]) for t in titles]


@pytest.fixture
def protocol():
    return Protocol.from_toml(EXAMPLE)


def test_parse_decision_variants():
    assert parse_decision('{"P":"NO","I":"YES","decision":"REMOVE"}', ["P", "I"]) == (
        "REMOVE",
        "P: NO",
    )
    assert parse_decision("thinking...\nFinal answer: KEEP")[0] == "KEEP"
    assert parse_decision("P: NO\nI: YES", ["P", "I"])[0] == "REMOVE"
    assert parse_decision("")[0] == "RETRY"
    assert parse_decision("no idea")[0] == "RETRY"


def test_protocol_prompts(protocol):
    art = {"title": "T", "abstract": "A", "authors": "", "year": "", "journal": "", "keywords": ""}
    p = protocol.screening_prompt(art)
    assert "school-age children" in p and '"decision": "KEEP/REMOVE"' in p and "TITLE: T" in p
    assert protocol.keys == ["P", "I", "C", "O", "S"]
    assert len(protocol.precision_criteria) == 5


def test_unanimous_split_and_deliberation(protocol, tmp_path):
    keep, remove, split = recs("garden trial", "beijing pm25", "borderline survey")

    # model C changes its mind in round 2 once it sees the other votes
    def rule_c(p):
        if "borderline" in p and "Round 1 votes" in p:
            return "KEEP"
        return "REMOVE" if ("beijing" in p or "borderline" in p) else "KEEP"

    models = [
        Fake("A", lambda p: "REMOVE" if "beijing" in p else "KEEP"),
        Fake("B", lambda p: "REMOVE" if "beijing" in p else "KEEP"),
        Fake("C", rule_c),
    ]
    out = Screener(protocol, models, tmp_path, progress=False).run(
        [keep, remove, split], precision=False
    )
    d = dict(zip(out.title, zip(out.decision, out.decided_in, strict=True), strict=True))
    assert d["garden trial"] == ("KEEP", "round1")
    assert d["beijing pm25"] == ("REMOVE", "round1")
    assert d["borderline survey"] == ("KEEP", "round2")


def test_unresolved_after_three_rounds_and_precision(protocol, tmp_path):
    stubborn, strict = recs("stubborn case", "fails strict criteria")
    models = [
        Fake("A", lambda p: "KEEP"),
        Fake("B", lambda p: "REMOVE" if "stubborn" in p or "STRICTER" in p else "KEEP"),
        Fake("C", lambda p: "REMOVE" if "STRICTER" in p and "fails" in p else "KEEP"),
    ]
    models[0].rule = lambda p: "REMOVE" if "STRICTER" in p and "fails" in p else "KEEP"
    out = Screener(protocol, models, tmp_path, progress=False).run([stubborn, strict])
    d = dict(zip(out.title, zip(out.decision, out.decided_in, strict=True), strict=True))
    assert d["stubborn case"] == ("REMOVE", "unresolved after round3")
    assert d["fails strict criteria"] == ("REMOVE", "round4")


def test_unparseable_answers_fall_back_then_keep(protocol, tmp_path):
    (rec,) = recs("anything")
    mute = Fake("A", lambda p: "I cannot decide")
    out = Screener(protocol, [mute], tmp_path, progress=False).run([rec], precision=False)
    assert out.decision[0] == "KEEP"
    assert "kept by default" in out["round1:A:reason"][0]
    assert mute.calls == 2  # main prompt + short fallback prompt


def test_checkpoints_resume_without_new_calls(protocol, tmp_path):
    records = recs("a", "b", "c")
    m = Fake("A", lambda p: "KEEP")
    Screener(protocol, [m], tmp_path, progress=False).run(records, precision=False)
    m2 = Fake("A", lambda p: "REMOVE")
    out = Screener(protocol, [m2], tmp_path, progress=False).run(records, precision=False)
    assert m2.calls == 0 and (out.decision == "KEEP").all()


def test_prisma_counts(protocol, tmp_path):
    records = recs("a", "b")
    out = Screener(
        protocol,
        [Fake("A", lambda p: "REMOVE" if "TITLE: b" in p else "KEEP")],
        tmp_path,
        progress=False,
    ).run(records, precision=False)
    c = prisma_counts(records + recs("a"), records, out)
    assert c["duplicates_removed"] == 1 and c["to_human_screening"] == 1


def test_cli_end_to_end(tmp_path, monkeypatch):
    calls = []

    def fake_call(self, system, prompt, retries=3):
        calls.append(self.name)
        # match the record titles, not words that also appear in the protocol's examples
        bad = "TITLE: PM2.5 exposure" in prompt or (
            "STRICTER" in prompt and "TITLE: Sustainability attitudes of university" in prompt
        )
        return json.dumps({"decision": "REMOVE" if bad else "KEEP"})

    monkeypatch.setattr("llmscreen.llm.OllamaModel.__call__", fake_call)
    data = Path(__file__).parent / "data"
    main([str(EXAMPLE), str(data), "-o", str(tmp_path)])
    prisma = json.loads((tmp_path / "prisma.json").read_text())
    assert prisma["identified_total"] == 6 and prisma["unique_records"] == 4
    assert prisma["to_human_screening"] == 2  # garden trial and eco-anxiety study
    for f in ("to_screen.ris", "removed.ris", "screening.csv", "audit_trail.xlsx", "dedup_log.csv"):
        assert (tmp_path / f).exists()
    assert set(calls) == {"qwen3:14b", "mistral-nemo:12b", "gemma3:12b"}
