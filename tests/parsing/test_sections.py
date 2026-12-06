import pytest

from src.parsing.paper import parse_paper
from src.parsing.sections import (
    Section,
    canonical_name,
    estimate_tokens,
    fit_to_budget,
    split_sections,
)

FILLER = "This sentence is filler text for a test section body. "


def test_markdown_headings_split():
    text = (
        "# Abstract\nA" + FILLER + "\n"
        "# 1 Introduction\nB" + FILLER + "\n"
        "## 1.1 Scope\nC-scope" + FILLER + "\n"
        "# 2 Method\nD" + FILLER + "\n"
    )
    sections = split_sections(text)
    assert [s.name for s in sections] == ["abstract", "introduction", "methods"]
    assert "C-scope" in sections[1].text


def test_pymupdf4llm_style_title_and_bold_headings():
    text = (
        "# **A Paper Title That Is Long**\nAuthor One, Author Two\n\n"
        "## **Abstract** \nWe do things." + FILLER + "\n"
        "## **1 Introduction** \nIntro." + FILLER + "\n"
        "### **1.1 Motivation** \nWhy-text." + FILLER + "\n"
        "## **2 Related Work** \nPrior." + FILLER + "\n"
        "## **References** \n[1] A. Author. A referenced paper title. 2020.\n"
    )
    sections = split_sections(text)
    assert [s.name for s in sections] == [
        "front_matter", "abstract", "introduction", "related_work", "references"
    ]
    assert "Author One" in sections[0].text
    assert "Why-text" in sections[2].text
    assert sections[2].title == "1 Introduction"


def test_numbered_and_roman_headings():
    text = (
        "I. INTRODUCTION\n" + FILLER * 3 + "\n\n"
        "3 Experiments\n" + FILLER * 3 + "\n"
    )
    names = [s.name for s in split_sections(text)]
    assert names == ["introduction", "experiments"]


def test_no_headings_gives_body():
    sections = split_sections(FILLER * 40)
    assert len(sections) == 1
    assert sections[0].name == "body"
    assert sections[0].title == "Body"


def test_front_matter_kept():
    text = "My Title\nJane Doe, Some University\n\nAbstract\n" + FILLER * 3 + "\n1 Introduction\n" + FILLER
    sections = split_sections(text)
    assert sections[0].name == "front_matter"
    assert "Jane Doe" in sections[0].text
    assert sections[1].name == "abstract"


def test_limitations_and_ethics_canonical():
    assert canonical_name("Limitations") == "limitations"
    assert canonical_name("Ethics Statement") == "ethics"
    assert canonical_name("5 Ablation Studies") == "experiments"
    assert canonical_name("3 Proposed Approach") == "methods"
    assert canonical_name("6 Conclusion and Discussion") == "conclusion"
    assert canonical_name("3 BERT") == "other"


def test_fit_to_budget_splits_long_section():
    paragraphs = [f"Paragraph {i}. " + FILLER * 6 for i in range(60)]
    sec = Section(name="experiments", title="Experiments", text="\n\n".join(paragraphs))
    assert len(sec.text) >= 20000
    parts = fit_to_budget([sec], 2500)
    assert len(parts) >= 3
    assert all(estimate_tokens(p.text) <= 2500 for p in parts)
    assert parts[0].label == f"Experiments (part 1/{len(parts)})"
    joined = "\n\n".join(p.text for p in parts)
    assert all(p in joined for p in paragraphs)


def test_fit_to_budget_single_giant_paragraph():
    sec = Section(name="methods", title="Methods", text="x" * 30000)
    parts = fit_to_budget([sec], 2500)
    assert all(estimate_tokens(p.text) <= 2500 for p in parts)
    assert sum(len(p.text) for p in parts) == 30000


def test_fit_to_budget_keeps_short_section_whole():
    sec = Section(name="abstract", title="Abstract", text=FILLER)
    parts = fit_to_budget([sec], 2500)
    assert parts == [sec]
    assert parts[0].label == "Abstract"


def test_parse_paper_markdown_file(tmp_path):
    path = tmp_path / "paper.md"
    path.write_text(
        "# Abstract\n" + FILLER * 4 + "\n# References\n[1] A. Author. A long enough reference entry.\n",
        encoding="utf-8",
    )
    paper = parse_paper(path)
    assert [s.name for s in paper.sections] == ["abstract", "references"]
    assert len(paper.references) == 1


def test_appendix_heading_with_suffix_is_top_level():
    text = (
        "## **References** \n- A. Author. 2020. Some referenced paper title.\n\n"
        "## **Appendix for A Paper Title** \n## **A Additional Details** \nDetails." + FILLER + "\n"
    )
    names = [s.name for s in split_sections(text)]
    assert names == ["references", "appendix"]


def test_unnamed_section_between_intro_and_experiments_is_methods():
    text = (
        "## **1 Introduction** \nI." + FILLER + "\n"
        "## **2 Related Work** \nR." + FILLER + "\n"
        "## **3 BERT** \nM." + FILLER + "\n"
        "## **4 Experiments** \nE." + FILLER + "\n"
        "## **5 Some Other Thing** \nO." + FILLER + "\n"
    )
    names = [s.name for s in split_sections(text)]
    assert names == ["introduction", "related_work", "methods", "experiments", "other"]


# ---------- back matter: appendices after References are reviewable; the authors' checklist is not ----------

BACK_MATTER = (
    "## **1 Introduction** \nI." + FILLER + "\n"
    "## **References** \n- A. Author. 2020. Some referenced paper title.\n"
    "- B. Author. 2021. Another referenced paper title.\n\n"
    "## **A Data** \nThe corpus is released under a CC BY 4.0 licence.\n\n"
    "## **B Implementation Details** \nWe train on one GPU for two hours.\n\n"
    "### **<u>ACL 2023 Responsible NLP Checklist</u>** \n"
    "- B2. Did you discuss the license? _Appendix A_\n"
)


def test_lettered_appendices_after_references_become_one_appendix_section():
    secs = split_sections(BACK_MATTER)
    assert [s.name for s in secs] == ["introduction", "references", "appendix", "author_checklist"]
    refs, app = secs[1], secs[2]
    assert "CC BY 4.0" not in refs.text and "Another referenced paper title" in refs.text
    assert app.title == "Appendices"
    assert "## **A Data**" in app.text and "CC BY 4.0 licence" in app.text and "two hours" in app.text
    assert "Responsible NLP" not in app.text


def test_reference_list_no_longer_counts_appendix_or_checklist_lines():
    from src.parsing.references import extract_references

    assert len(extract_references(split_sections(BACK_MATTER))) == 2


def test_checklist_alone_after_references_is_split_off():
    text = ("## **References** \n- A. Author. 2020. Some referenced paper title.\n\n"
            "### **ACL 2023 Responsible NLP Checklist** \n- A1. Did you describe the limitations? _Yes_\n")
    assert [s.name for s in split_sections(text)] == ["references", "author_checklist"]


def test_any_top_level_section_after_references_is_appendix():
    text = ("## **1 Introduction** \nI." + FILLER + "\n"
            "## **References** \n- A. Author. 2020. Some referenced paper title.\n\n"
            "## **7 Extra Experiments** \nMore results." + FILLER + "\n")
    assert [s.name for s in split_sections(text)] == ["introduction", "references", "appendix"]


def test_plain_text_lettered_appendix_after_references():
    text = ("1 Introduction\nI." + FILLER + "\n"
            "References\nA. Author. 2020. Some referenced paper title.\n\n"
            "A Data\nThe corpus is released under a CC BY 4.0 licence.\n")
    secs = split_sections(text)
    assert [s.name for s in secs] == ["introduction", "references", "appendix"]
    assert "CC BY 4.0" in secs[2].text


def test_lettered_heading_before_references_is_untouched():
    text = "## **1 Introduction** \nI.\n## **A Note** \nN.\n## **References** \n- A. Author. 2020. Title here.\n"
    assert "appendix" not in [s.name for s in split_sections(text)]


@pytest.mark.parametrize("heading, name", [
    ("1 Introduction and Related Work", "introduction"),
    ("Introduction and Background", "introduction"),
    ("4 Results and Discussion", "experiments"),
    ("Discussion and Conclusion", "discussion"),
    ("5 Conclusion and Future Work", "conclusion"),
    ("Conclusions and Limitations", "conclusion"),
    ("2 Methods and Data", "methods"),
    ("Experiments and Results", "experiments"),
    ("Related Work and Motivation", "related_work"),
])
def test_heading_starting_with_a_section_name_takes_that_name(heading, name):
    assert canonical_name(heading) == name


@pytest.mark.parametrize("heading, name", [
    ("2 Related Work", "related_work"),
    ("Background", "related_work"),
    ("3 Proposed Model", "methods"),
    ("Error Analysis", "experiments"),
    ("Broader Impact", "ethics"),
])
def test_headings_without_a_leading_section_name_keep_keyword_matching(heading, name):
    assert canonical_name(heading) == name


def test_combined_introduction_heading_is_the_introduction_section():
    text = "Title\n\n# 1 Introduction and Related Work\n\nWe study X.\n\n# 2 Method\n\nWe do Y.\n"
    assert [s.name for s in split_sections(text)] == ["front_matter", "introduction", "methods"]
