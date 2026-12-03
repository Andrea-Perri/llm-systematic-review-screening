"""LLM-assisted title/abstract screening for systematic reviews, with local models."""

from .dedup import deduplicate
from .llm import OllamaModel, parse_decision
from .prefilter import ProximityFilter
from .prisma import prisma_counts
from .protocol import Protocol
from .records import Record, read_records, write_ris
from .screen import Screener

__version__ = "0.1.0"
__all__ = [
    "OllamaModel",
    "Protocol",
    "ProximityFilter",
    "Record",
    "Screener",
    "deduplicate",
    "parse_decision",
    "prisma_counts",
    "read_records",
    "write_ris",
]
