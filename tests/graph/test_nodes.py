from langgraph.types import Send

from src.graph.nodes import aggregate_node, compliance_node, parse_node, plan_node, route_sections
from src.graph.state import SectionOutcome
from src.llm.schemas import CheckVerdict
from src.parsing.sections import Section, estimate_tokens
from src.scoring.score import compute_score


def verdict(check_id, v, quote=""):
    return CheckVerdict(check_id=check_id, verdict=v, paper_quote=quote,
                        guideline_chunk_id=f"arr:{check_id}", rationale="reason given")


def outcome(name, title, verdicts=(), part=1, total=1, invalid=None):
    sec = Section(name=name, title=title, text="text", part=part, total_parts=total)
    return SectionOutcome(section=sec, passages=[], review=None, verdicts=list(verdicts),
                          errors=[], invalid_checks=invalid or {})


def test_parse_node_reads_file(tmp_path, make_deps):
    path = tmp_path / "p.md"
    path.write_text("# Abstract\n" + "Some abstract words here. " * 20, encoding="utf-8")
    out = parse_node({"file_path": str(path), "venue": "arr"}, make_deps([]))
    assert out["paper"].sections[0].name == "abstract"
    assert out["timings"][0].node == "parse"


def test_plan_node_drops_references_and_respects_budget(sample_paper, make_deps):
    long = sample_paper.model_copy(deep=True)
    long.sections[3] = long.sections[3].model_copy(update={"text": ("Long results paragraph. " * 200 + "\n\n") * 6})
    deps = make_deps([])
    parts = _sections(plan_node({"paper": long, "venue": "arr"}, deps))
    assert "references" not in {p.name for p in parts}
    assert all(estimate_tokens(p.text) <= deps.settings.section_token_budget for p in parts)
    assert sum(p.name == "experiments" for p in parts) >= 2


def test_plan_node_keeps_acknowledgments(sample_paper, make_deps):
    paper = sample_paper.model_copy(deep=True)
    paper.sections.insert(5, Section(name="acknowledgments", title="Acknowledgments", text="We thank the funders."))
    parts = _sections(plan_node({"paper": paper, "venue": "arr"}, make_deps([])))
    assert "acknowledgments" in {p.name for p in parts}


def _sections(out):
    return [t["section"] for t in out["plan"]]


def test_plan_assigns_llm_checks_by_applies_to(sample_paper, make_deps):
    plan = plan_node({"paper": sample_paper, "venue": "arr"}, make_deps([]))["plan"]
    by_name = {t["section"].name: t["check_ids"] for t in plan}
    assert by_name["methods"] == ["ARR-REPRO-01"]
    assert by_name["experiments"] == ["ARR-REPRO-01", "ARR-REPRO-02"]
    assert by_name["abstract"] == []
    assert all(t["venue"] == "arr" for t in plan)


def test_route_sections_sends_each_planned_task(sample_paper, make_deps):
    plan = plan_node({"paper": sample_paper, "venue": "arr"}, make_deps([]))["plan"]
    sends = route_sections({"plan": plan, "venue": "arr"})
    assert len(sends) == len(plan)
    assert all(isinstance(s, Send) and s.node == "review_section" for s in sends)
    assert [s.arg for s in sends] == plan


def test_route_sections_empty_plan_goes_to_compliance():
    assert route_sections({"plan": [], "venue": "arr"}) == "compliance"


def test_compliance_node_merges_and_runs_deterministic(sample_paper, make_deps):
    outcomes = [
        outcome("methods", "2 Method", [verdict("ARR-REPRO-01", "fail")], 1, 2),
        outcome("methods", "2 Method", [verdict("ARR-REPRO-01", "pass", "learning rate")], 2, 2),
    ]
    results = compliance_node({"paper": sample_paper, "venue": "arr", "outcomes": outcomes}, make_deps([]))["check_results"]
    by_id = {r.check_id: r for r in results}
    assert [r.check_id for r in results] == ["ARR-STRUCT-01", "ARR-STRUCT-02", "ARR-REPRO-01", "ARR-REPRO-02"]
    assert by_id["ARR-STRUCT-01"].method == "deterministic" and by_id["ARR-STRUCT-01"].verdict == "pass"
    assert by_id["ARR-REPRO-01"].verdict == "pass"
    assert by_id["ARR-REPRO-01"].evidence_section == "2 Method (part 2/2)"
    assert by_id["ARR-REPRO-02"].verdict == "unverified"


def test_compliance_marks_unverified_on_errors(sample_paper, make_deps):
    outcomes = [outcome("experiments", "3 Experiments", [verdict("ARR-REPRO-01", "fail")],
                        invalid={"ARR-REPRO-02": "pass verdict without a paper_quote"})]
    results = compliance_node({"paper": sample_paper, "venue": "arr", "outcomes": outcomes}, make_deps([]))["check_results"]
    by_id = {r.check_id: r for r in results}
    assert by_id["ARR-REPRO-02"].verdict == "unverified"
    assert "LLM output invalid for: 3 Experiments (pass verdict without a paper_quote)" in by_id["ARR-REPRO-02"].rationale
    assert by_id["ARR-REPRO-01"].verdict == "fail"  # the other check in the same answer still counts


def test_aggregate_matches_compute_score(sample_paper, make_deps):
    results = compliance_node({"paper": sample_paper, "venue": "arr", "outcomes": []}, make_deps([]))["check_results"]
    out = aggregate_node({"check_results": results}, make_deps([]))
    assert out["score"] == compute_score(results)


def test_plan_node_drops_authors_checklist_but_reviews_appendix(sample_paper, make_deps):
    paper = sample_paper.model_copy(deep=True)
    paper.sections += [Section(name="appendix", title="Appendices", text="A Data. Released under CC BY."),
                       Section(name="author_checklist", title="Responsible NLP Checklist", text="B2. Yes.")]
    names = {p.name for p in _sections(plan_node({"paper": paper, "venue": "arr"}, make_deps([])))}
    assert "appendix" in names and "author_checklist" not in names


def test_plan_tasks_carry_the_papers_section_names():
    from src.graph.nodes import plan_task
    from src.parsing.sections import Section

    sec = Section(name="methods", title="2 Methods", text="x")
    t = plan_task(sec, "arr", type("C", (), {"items": []})(), paper_sections=["abstract", "methods"])
    assert t["paper_sections"] == ["abstract", "methods"]
