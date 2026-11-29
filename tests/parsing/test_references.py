from src.parsing.references import extract_references
from src.parsing.sections import Section


def _refs(text: str) -> list[str]:
    return extract_references([Section(name="references", title="References", text=text)])


def test_extract_references_bracketed():
    text = (
        "[1] A. Author and B. Author. First paper title. In Proc. X, 2020.\n"
        "[2] C. Author. Second paper title that wraps\nonto a second line. 2021.\n"
        "[3] D. Author. Third paper title. Journal Y, 2019.\n"
    )
    refs = _refs(text)
    assert len(refs) == 3
    assert "onto a second line" in refs[1]


def test_extract_references_numbered():
    text = "1. A. Author. First paper title here. 2020.\n2. B. Author. Second paper title. 2021.\n"
    assert len(_refs(text)) == 2


def test_extract_references_blank_line_separated_and_short_dropped():
    text = "Devlin et al. 2019. BERT: pre-training of transformers.\n\nshort\n\nVaswani et al. 2017. Attention is all you need.\n"
    assert len(_refs(text)) == 2


def test_no_references_section():
    assert extract_references([Section(name="abstract", title="Abstract", text="x" * 50)]) == []


def test_extract_references_markdown_bullets():
    text = (
        "- Alan Akbik and Roland Vollgraf. 2018. Contextual string embeddings.\n\n"
        "- Rami Al-Rfou and Llion Jones. 2018. Character-level language modeling.\n\n"
        "- Rie Ando and Tong Zhang. 2005. A framework for learning predictive structures.\n"
        "1. a stray numbered line inside an entry should not win\n"
    )
    assert len(_refs(text)) == 3
