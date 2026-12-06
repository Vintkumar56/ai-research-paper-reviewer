from src.parsing.paper import ParsedPaper
from src.parsing.sections import Section
from src.rag.checklist import ChecklistItem
from src.scoring.deterministic import run_deterministic

WORDS = " ".join(f"word{i}" for i in range(40))


def item(kind, params, id_="ARR-STRUCT-01"):
    return ChecklistItem(
        id=id_, category="structure", rule="A rule.", applies_to=["paper"], method="deterministic",
        deterministic={"kind": kind, "params": params}, weight=2,
        source_url="https://example.org/f", source_section="S",
    )


def paper(*sections, refs=(), text=None):
    secs = [Section(name=n, title=t, text=b) for n, t, b in sections]
    return ParsedPaper(text=text if text is not None else "\n".join(s.text for s in secs), sections=secs, references=list(refs))


def test_section_present_pass_and_fail():
    it = item("section_present", {"section": "limitations"})
    ok = run_deterministic(it, paper(("limitations", "Limitations", WORDS)), "arr")
    assert ok.verdict == "pass" and "Limitations" in ok.rationale
    assert ok.guideline_chunk_id == "arr:ARR-STRUCT-01" and ok.method == "deterministic"
    missing = run_deterministic(it, paper(("abstract", "Abstract", WORDS)), "arr")
    assert missing.verdict == "fail" and "limitations" in missing.rationale
    short = run_deterministic(it, paper(("limitations", "Limitations", "too short")), "arr")
    assert short.verdict == "fail" and "2 words" in short.rationale


def test_section_absent_pass_and_fail():
    it = item("section_absent", {"section": "acknowledgments"})
    assert run_deterministic(it, paper(("abstract", "Abstract", WORDS)), "arr").verdict == "pass"
    bad = run_deterministic(it, paper(("acknowledgments", "Acknowledgements", "We thank our funders.")), "arr")
    assert bad.verdict == "fail"
    assert "Acknowledgements" in bad.rationale


def test_abstract_max_words_reports_count():
    it = item("abstract_max_words", {"max_words": 250})
    long_abs = " ".join(["w"] * 287)
    r = run_deterministic(it, paper(("abstract", "Abstract", long_abs)), "ieee")
    assert r.verdict == "fail" and r.rationale == "abstract has 287 words; limit 250"
    assert run_deterministic(it, paper(("abstract", "Abstract", WORDS)), "ieee").verdict == "pass"
    assert run_deterministic(it, paper(("introduction", "Intro", WORDS)), "ieee").verdict == "not_applicable"


def test_front_matter_label_index_terms():
    it = item("front_matter_label", {"pattern": "index terms|keywords"})
    p = paper(("front_matter", "Front matter", "A Title\nIndex Terms—retrieval, review"), ("introduction", "Intro", WORDS))
    r = run_deterministic(it, p, "ieee")
    assert r.verdict == "pass" and "Index Terms" in r.evidence_quote
    assert run_deterministic(it, paper(("introduction", "Intro", WORDS)), "ieee").verdict == "fail"


def test_front_matter_label_ignores_late_mentions():
    it = item("front_matter_label", {"pattern": "ccs concepts"})
    late = "x " * 3000 + "CCS Concepts"
    p = paper(("introduction", "Intro", late))
    assert run_deterministic(it, p, "acm").verdict == "fail"


def test_min_references():
    it = item("min_references", {"min": 2})
    assert run_deterministic(it, paper(refs=["a reference entry one", "a reference entry two"]), "arr").verdict == "pass"
    r = run_deterministic(it, paper(refs=["only one reference entry"]), "arr")
    assert r.verdict == "fail" and r.rationale == "found 1 reference(s); need at least 2"
