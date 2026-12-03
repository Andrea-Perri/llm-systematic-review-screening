from pathlib import Path

from llmscreen import ProximityFilter, Record, deduplicate, read_records, write_ris
from llmscreen.records import parse_ris

DATA = Path(__file__).parent / "data"


def test_read_both_formats():
    recs = read_records(DATA)
    assert len(recs) == 6
    by_src = {r.database for r in recs}
    assert by_src == {"pubmed.txt", "scopus.ris"}
    garden = next(r for r in recs if r.pmid == "30000001")
    # MEDLINE continuation lines are joined, DOI is normalised to lower case
    assert garden.title.endswith("a cluster trial in Italy.")
    assert garden.doi == "10.1000/eer.2021.001"
    assert garden.issn == "13504622"
    assert garden.year == "2021"


def test_dedup_by_doi_and_by_composite_score():
    unique, log, near = deduplicate(read_records(DATA))
    assert len(unique) == 4
    steps = sorted(log.step)
    assert steps == ["composite", "doi"]  # garden trial by DOI, eco-anxiety study by similarity
    eco = next(r for r in unique if "eco-anxiety" in r.title)
    assert set(eco.sources) == {"scopus.ris", "pubmed.txt"}
    assert eco.pmid == "30000002"  # identifiers are merged from the duplicate


def test_same_database_records_are_not_merged():
    a = Record("Same title", doi="10.1/x", sources=["a.ris"], year="2020")
    b = Record("Same title", doi="10.1/y", sources=["a.ris"], year="2020")
    unique, log, _ = deduplicate([a, b])
    assert len(unique) == 2 and log.empty


def test_ris_round_trip(tmp_path):
    recs = read_records(DATA / "scopus.ris")
    write_ris(recs, tmp_path / "out.ris")
    again = parse_ris((tmp_path / "out.ris").read_text(), "out.ris")
    assert [r.title for r in again] == [r.title for r in recs]
    assert [r.doi for r in again] == [r.doi for r in recs]


def test_proximity_filter():
    f = ProximityFilter(
        blocks={
            "RISK": ['"risk perception"', "worry"],
            "ACT": ["adaptation", "behaviour"],
            "CLIM": ['"climate change"', "flood"],
        },
        required=["CLIM"],
        near=["RISK", "ACT"],
        window=5,
        exclude_title=r"\breview\b",
    )
    near = "x " * 60 + "flood risk perception predicts household adaptation in a survey"
    far = "risk perception was measured. " + "word " * 40 + "adaptation followed. climate change"
    assert f.keep("Flood risks", near)
    assert not f.keep("Flood risks", far)
    assert not f.keep("A review of flood risk perception", near)
