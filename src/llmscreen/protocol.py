"""Review protocol (topic, eligibility criteria, examples) read from a TOML file, and the
prompts built from it for each screening round. See ``examples/climate_education.toml``."""

import json
from dataclasses import dataclass, field

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

DEFAULT_SYSTEM = (
    "You are a systematic review researcher. You follow PRISMA guidelines rigorously. "
    "You are screening titles and abstracts. You base decisions on evidence present in the "
    "text, not on assumptions."
)

ANSWER_RULE = """Evaluate each criterion as YES, NO, or UNCLEAR.
Answer NO only when the record gives DIRECT EVIDENCE against the criterion.
If the information is simply not reported, answer UNCLEAR.
UNCLEAR means "the abstract does not tell me"; NO means "the abstract tells me it does not meet the criterion"."""

ARTICLE = """TITLE: {title}
AUTHORS: {authors}
YEAR: {year}
JOURNAL: {journal}
KEYWORDS: {keywords}
ABSTRACT: {abstract}"""


@dataclass
class Criterion:
    key: str
    question: str
    guidance: list[str] = field(default_factory=list)

    def render(self):
        return "\n".join([f"{self.key}: {self.question}", *(f"- {g}" for g in self.guidance)])


@dataclass
class Protocol:
    topic: str
    criteria: list[Criterion]
    system: str = DEFAULT_SYSTEM
    examples: list[dict] = field(default_factory=list)
    devils_advocate: bool = True
    deliberation_rules: list[str] = field(default_factory=list)
    final_rules: list[str] = field(default_factory=list)
    unresolved: str = "REMOVE"  # decision for records still split after the final round
    precision_topic: str = ""
    precision_criteria: list[Criterion] = field(default_factory=list)
    precision_rules: list[str] = field(default_factory=list)

    @classmethod
    def from_toml(cls, path):
        with open(path, "rb") as f:
            cfg = tomllib.load(f)
        review = cfg["review"]
        prec = cfg.get("precision", {})
        crit = lambda items: [Criterion(**c) for c in items]  # noqa: E731
        return cls(
            topic=review["topic"].strip(),
            criteria=crit(cfg["criteria"]),
            system=review.get("system", DEFAULT_SYSTEM).strip(),
            examples=cfg.get("examples", []),
            devils_advocate=review.get("devils_advocate", True),
            deliberation_rules=cfg.get("deliberation", {}).get("rules", []),
            final_rules=cfg.get("final", {}).get("rules", []),
            unresolved=cfg.get("final", {}).get("unresolved", "REMOVE").upper(),
            precision_topic=prec.get("topic", "").strip(),
            precision_criteria=crit(prec.get("criteria", [])),
            precision_rules=prec.get("rules", []),
        )

    @property
    def keys(self):
        return [c.key for c in self.criteria]

    def _format(self, criteria):
        schema = {c.key: "YES/NO/UNCLEAR" for c in criteria} | {"decision": "KEEP/REMOVE"}
        return "Respond with ONLY a JSON object, nothing else:\n" + json.dumps(schema)

    def screening_prompt(self, article):
        parts = [
            "Screen this record for a systematic review by evaluating each eligibility criterion.",
            f"=== REVIEW TOPIC ===\n{self.topic}",
            f"=== ELIGIBILITY CRITERIA ===\n{ANSWER_RULE}\n\n"
            + "\n\n".join(c.render() for c in self.criteria),
            "=== DECISION RULE ===\n- If ANY criterion is NO -> REMOVE\n"
            "- If ALL criteria are YES or UNCLEAR -> KEEP",
        ]
        if self.devils_advocate:
            parts.append(
                "=== DEVIL'S ADVOCATE ===\nIf your decision is REMOVE, ask yourself: is there any "
                "reasonable reading under which this record could be relevant? If yes, KEEP."
            )
        if self.examples:
            shots = [
                f"TITLE: {e['title']}\nABSTRACT: {e['abstract']}\n{json.dumps(e['answer'])}"
                for e in self.examples
            ]
            parts.append("=== EXAMPLES ===\n" + "\n\n".join(shots))
        parts += [
            f"=== RECORD TO SCREEN ===\n{ARTICLE.format(**article)}",
            self._format(self.criteria),
        ]
        return "\n\n".join(parts)

    def deliberation_prompt(self, article, history):
        """``history`` is a list of (round label, {model: (decision, reason)})."""
        votes = "\n\n".join(
            f"=== {label} ===\n" + "\n".join(f"  {m}: {d} ({r[:60]})" for m, (d, r) in v.items())
            for label, v in history
        )
        final = len(history) > 1
        rules = self.final_rules if final else self.deliberation_rules
        head = (
            "This record has been screened several times by independent reviewers without "
            "consensus. This is the FINAL attempt: decide which position has stronger evidence."
            if final
            else "You previously screened this record for a systematic review. The independent "
            "reviewers disagreed. Re-evaluate carefully, considering their reasoning."
        )
        parts = [
            head,
            votes,
            f"Review topic: {self.topic}",
            "A criterion is NO only with DIRECT EVIDENCE against it. Missing information = UNCLEAR.",
            *rules,
            "=== CRITERIA ===\n" + "\n".join(f"{c.key}: {c.question}" for c in self.criteria),
            ARTICLE.format(**article),
            self._format(self.criteria),
        ]
        return "\n\n".join(p for p in parts if p)

    def precision_prompt(self, article):
        parts = [
            "You are screening records that PASSED an initial relevance check. Apply STRICTER "
            "criteria to decide whether each record truly belongs in the review.",
            f"=== REVIEW TOPIC ===\n{self.precision_topic or self.topic}",
            "=== STRICT ELIGIBILITY CRITERIA ===\n"
            + "\n\n".join(c.render() for c in self.precision_criteria),
            "=== DECISION ===\n- ALL criteria must be YES for KEEP\n- ANY NO = REMOVE\n"
            "- Use UNCLEAR only when the abstract gives no information on a criterion\n"
            + "\n".join(f"- {r}" for r in self.precision_rules),
            f"=== RECORD ===\n{ARTICLE.format(**article)}",
            self._format(self.precision_criteria),
        ]
        return "\n\n".join(parts)

    def fallback_prompt(self, article):
        """Short question used once when a model's answer cannot be parsed."""
        return (
            f"Is this record relevant to a systematic review on: {self.topic}\n"
            f"TITLE: {article['title']}\nABSTRACT: {article['abstract'][:1500]}\n"
            'Respond with JSON: {"decision": "KEEP"} or {"decision": "REMOVE"}'
        )
