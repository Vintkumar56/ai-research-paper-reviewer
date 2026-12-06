from src.llm.prompts import compliance_messages, render_passages, review_messages
from src.parsing.sections import Section, estimate_tokens
from src.rag.checklist import ChecklistItem
from src.rag.corpus import GuidelineChunk
from src.rag.store import RetrievedPassage


def passage(i: int, words: int = 30) -> RetrievedPassage:
    return RetrievedPassage(score=0.5, chunk=GuidelineChunk(
        chunk_id=f"arr:formatting#{i}", venue="arr", kind="official",
        source_file="data/guidelines/raw/arr/formatting.md", section="Limitations",
        text=" ".join(f"guide{i}w{n}" for n in range(words)),
    ))


def check(i: int) -> ChecklistItem:
    return ChecklistItem(id=f"ARR-REPRO-{i:02d}", category="ethics_reproducibility",
                         rule=f"Rule number {i} about reporting experimental details clearly.",
                         applies_to=["experiments"], method="llm", weight=1,
                         source_url="https://example.org/c", source_section="C")


A = Section(name="methods", title="3 Method", text="ALPHA method text with details.")
B = Section(name="experiments", title="4 Experiments", text="BETA results text.")


def test_render_passages_format():
    out = render_passages([passage(0)])
    assert out.startswith("[arr:formatting#0] (data/guidelines/raw/arr/formatting.md § Limitations) guide0w0")


def test_review_prompt_contains_only_this_section():
    system, user = review_messages(A, [passage(0)], "arr")
    assert "ALPHA" in user and "BETA" not in user and "BETA" not in system
    assert "3 Method" in user
    assert "verbatim" in system.lower()


def test_prompts_list_every_chunk_id_and_check_id():
    ps = [passage(i) for i in range(3)]
    checks = [check(i) for i in range(1, 4)]
    _, user = compliance_messages(B, checks, ps, "arr")
    for p in ps:
        assert f"[{p.chunk.chunk_id}]" in user
    for c in checks:
        assert c.id in user and c.rule in user
    _, ruser = review_messages(B, ps, "arr")
    for p in ps:
        assert f"[{p.chunk.chunk_id}]" in ruser


def test_compliance_prompt_has_no_score_request():
    system, _ = compliance_messages(B, [check(1)], [passage(0)], "arr")
    assert "score" not in system.lower()
    system, _ = review_messages(B, [passage(0)], "arr")
    assert "score" not in system.lower()


def test_typical_prompt_fits_budget():
    big = Section(name="experiments", title="Experiments", text="x" * int(2500 * 3.5))
    assert estimate_tokens(big.text) <= 2500
    ps = [passage(i, words=180) for i in range(4)] + [passage(10 + i, words=40) for i in range(8)]
    system, user = compliance_messages(big, [check(i) for i in range(1, 9)], ps, "arr")
    assert estimate_tokens(system + user) <= 8192 - 1024


def test_compliance_prompt_says_quote_first_and_never_pass_without_quote():
    system, _ = compliance_messages(B, [check(1)], [passage(0)], "arr")
    assert "find the quote first; if you cannot quote supporting text, the verdict is fail or not_applicable, never pass." in system.lower()


def test_compliance_prompt_has_one_synthetic_example_in_field_order():
    system, user = compliance_messages(B, [check(1)], [passage(0)], "arr")
    assert system.count("EXAMPLE") == 1
    assert "made-up" in system.lower()
    ex = system[system.index("EXAMPLE"):]
    assert ex.index('"paper_quote"') < ex.index('"verdict"')
    assert '"verdict": "pass"' in ex and '"verdict": "fail"' in ex
    assert "EXAMPLE" not in user  # the example never mixes with the real section text


def test_review_prompt_rejects_could_benefit_comments():
    system, _ = review_messages(A, [passage(0)], "arr")
    assert "could benefit from" in system


def test_review_prompt_requires_a_quote_for_every_comment_and_no_filler():
    system, _ = review_messages(A, [passage(0)], "arr")
    assert "Every comment (strength, weakness or suggestion) must have a paper_quote" in system
    assert "generic praise" in system and "a section the paper already has" in system
