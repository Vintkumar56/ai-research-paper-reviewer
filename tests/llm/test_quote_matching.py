"""Quote verification against PDF-style extracted text (synthetic samples written for these tests)."""

import pytest

from src.llm.schemas import quote_in_text

# Synthetic text shaped like PDF extraction output: hard line breaks, line-end hyphenation,
# ligature glyphs, soft hyphens, non-breaking spaces and typographic quotes/dashes.
PDF_TEXT = (
    "We apply subword tokeni-\nzation before training and report state-of-\nthe-art\n"
    "results on two bench-\n   marks. Our method is more eﬃcient than the base-\nline and uses ﬁve\n"
    "random seeds. The vocabu­lary has 32 000 entries. We call this the “split‑merge” "
    "step; scores range 0–1 and the loss is −log p. Training took 3 days—on one GPU."
)


@pytest.mark.parametrize("quote", [
    "subword tokenization before training",          # line-end hyphen joined
    "report state-of-the-art results",               # compound word broken at its own hyphen
    "results on two benchmarks",                     # hyphen + newline + indentation
    "more efficient than the baseline",              # ffi ligature + hyphenation
    "uses five random seeds",                        # fi ligature + line break
    "The vocabulary has 32 000 entries",             # soft hyphen + non-breaking space
    'We call this the "split-merge" step',           # curly quotes + non-breaking hyphen
    "scores range 0-1 and the loss is -log p",       # en dash + minus sign
    "Training took 3 days-on one GPU",               # em dash
    "subword tokeni- zation",                        # model copied the hyphen, newline became a space
    "subword tokeni-\nzation before",                # model copied the raw break
])
def test_pdf_style_quotes_match(quote):
    assert quote_in_text(quote, PDF_TEXT)


@pytest.mark.parametrize("quote", [
    "subword tokenisation before training",          # different spelling
    "uses six random seeds",                         # different fact
    "state of the art results on three benchmarks",  # paraphrase
    "",
    " ... ",
])
def test_non_matching_quotes_are_rejected(quote):
    assert not quote_in_text(quote, PDF_TEXT)
