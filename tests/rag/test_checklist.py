from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from src.rag.checklist import Checklist, load_checklist

FIXTURE_DIR = Path("tests/fixtures/checklists")


def _raw() -> dict:
    return yaml.safe_load((FIXTURE_DIR / "test.yaml").read_text(encoding="utf-8"))


def _llm_item(i: int, section: str = "methods") -> dict:
    return {
        "id": f"ARR-EXTRA-{i:02d}", "category": "presentation", "rule": f"Rule {i}.",
        "applies_to": [section], "method": "llm", "weight": 1,
        "source_url": "https://example.org/x", "source_section": "X",
    }


def test_loads_fixture():
    cl = load_checklist("test", FIXTURE_DIR)
    assert cl.venue == "arr"
    assert len(cl.items) == 4
    assert cl.items[0].deterministic.kind == "section_present"
    assert sum(i.method == "llm" for i in cl.items) == 2


def test_duplicate_ids_rejected():
    raw = _raw()
    raw["items"][1]["id"] = raw["items"][0]["id"]
    with pytest.raises(ValidationError, match="duplicate"):
        Checklist.model_validate(raw)


def test_llm_item_cannot_target_paper():
    raw = _raw()
    raw["items"][2]["applies_to"] = ["paper"]
    with pytest.raises(ValidationError, match="paper"):
        Checklist.model_validate(raw)


def test_deterministic_requires_spec():
    raw = _raw()
    del raw["items"][0]["deterministic"]
    with pytest.raises(ValidationError, match="deterministic"):
        Checklist.model_validate(raw)


def test_llm_item_must_not_have_spec():
    raw = _raw()
    raw["items"][2]["deterministic"] = {"kind": "min_references", "params": {"min": 1}}
    with pytest.raises(ValidationError, match="deterministic"):
        Checklist.model_validate(raw)


def test_prefix_must_match_venue():
    raw = _raw()
    raw["items"][0]["id"] = "IEEE-STRUCT-01"
    with pytest.raises(ValidationError, match="prefix"):
        Checklist.model_validate(raw)


def test_unknown_section_rejected():
    raw = _raw()
    raw["items"][2]["applies_to"] = ["methodz"]
    with pytest.raises(ValidationError, match="methodz"):
        Checklist.model_validate(raw)


def test_max_eight_llm_items_per_section():
    raw = _raw()
    raw["items"] += [_llm_item(i) for i in range(1, 8)]  # 7 + ARR-REPRO-01 = 8 on methods: ok
    Checklist.model_validate(raw)
    raw["items"].append(_llm_item(8))  # 9 on methods
    with pytest.raises(ValidationError, match="at most 8"):
        Checklist.model_validate(raw)


def test_section_absent_kind_accepted():
    raw = _raw()
    raw["items"].append({
        "id": "ARR-STRUCT-09", "category": "structure", "rule": "No acknowledgments in review version.",
        "applies_to": ["paper"], "method": "deterministic",
        "deterministic": {"kind": "section_absent", "params": {"section": "acknowledgments"}},
        "weight": 2, "source_url": "https://example.org/formatting", "source_section": "Acknowledgments",
    })
    cl = Checklist.model_validate(raw)
    assert cl.items[-1].deterministic.kind == "section_absent"
