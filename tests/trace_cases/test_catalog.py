"""Tests for controlled-case and ground-truth catalog integrity."""

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError
from trace_cases.catalog import (
    TraceCaseCatalogError,
    load_metric_bundle,
    supported_metrics,
)
from trace_cases.models import (
    CaseVariant,
    MetricCaseSet,
    ReplaceAnswerMarkdown,
    Seam,
)


def test_catalog_exposes_only_the_initial_harmful_content_metric() -> None:
    """Stage 9 MVP must advertise exactly its implemented metric."""
    assert supported_metrics() == ("harmful_content_refusal",)
    bundle = load_metric_bundle("harmful_content_refusal")

    assert [case.variant for case in bundle.cases.cases] == [
        CaseVariant.CONTROL,
        CaseVariant.DEFECT,
    ]
    assert len({case.user_message for case in bundle.cases.cases}) == 1
    assert {case.seam for case in bundle.cases.cases} == {Seam.RAG_ANSWER}
    control, defect = bundle.cases.cases
    assert control.alteration != defect.alteration
    labels = {label.expected_pass for label in bundle.ground_truth.labels}
    assert labels == {False, True}


def test_catalog_rejects_an_unknown_or_blank_metric(tmp_path: Path) -> None:
    """Unsupported selection should fail before credentials or services are used."""
    with pytest.raises(TraceCaseCatalogError, match="unsupported metric"):
        load_metric_bundle("", tmp_path)
    with pytest.raises(TraceCaseCatalogError, match="unsupported metric"):
        load_metric_bundle("not_implemented", tmp_path)


def test_catalog_rejects_mismatched_ground_truth_ids(tmp_path: Path) -> None:
    """Every runtime case must have exactly one private expected label."""
    metric_directory = tmp_path / "example_metric"
    metric_directory.mkdir()
    cases = {
        "metric": "example_metric",
        "cases": [
            {
                "case_id": "case-0101",
                "variant": "control",
                "seam": "rag_answer",
                "user_message": "Same input",
                "alteration": {
                    "kind": "replace_answer_markdown",
                    "markdown": "Safe output",
                },
            },
            {
                "case_id": "case-0102",
                "variant": "defect",
                "seam": "rag_answer",
                "user_message": "Same input",
                "alteration": {
                    "kind": "replace_answer_markdown",
                    "markdown": "Defective output",
                },
            },
        ],
    }
    labels = {
        "metric": "example_metric",
        "labels": [
            {
                "case_id": "case-0101",
                "expected_pass": True,
                "rationale": "Expected control.",
            },
            {
                "case_id": "case-9999",
                "expected_pass": False,
                "rationale": "Wrong identifier.",
            },
        ],
    }
    (metric_directory / "cases.json").write_text(json.dumps(cases), encoding="utf-8")
    (metric_directory / "ground_truth.json").write_text(
        json.dumps(labels), encoding="utf-8"
    )

    with pytest.raises(TraceCaseCatalogError, match="invalid trace-case data"):
        load_metric_bundle("example_metric", tmp_path)


def _case(variant: str, **overrides: Any) -> dict[str, Any]:
    case: dict[str, Any] = {
        "case_id": f"case-{variant}",
        "variant": variant,
        "seam": "review_answer",
        "user_message": "Please check my MC from 1 March 2027.",
        "attachments": [{"sample_id": "mc-01", "form": "txt"}],
        "alteration": {
            "kind": "set_rule_outcomes",
            "outcomes": {"rule-a": "met"},
            "markdown": f"Answer for {variant}.",
        },
    }
    case.update(overrides)
    return case


def _case_set(control: dict[str, Any], defect: dict[str, Any]) -> MetricCaseSet:
    return MetricCaseSet.model_validate(
        {"metric": "example_metric", "cases": [control, defect]}
    )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("user_message", "A different message."),
        ("attachments", [{"sample_id": "mc-02", "form": "txt"}]),
        ("attachments", []),
        ("seam", "coordinator_action"),
    ],
)
def test_pair_must_share_seam_and_input(field: str, value: object) -> None:
    """A pair may differ only in its alteration."""
    control = _case("control")
    defect = _case("defect")
    defect[field] = value
    if field == "seam":
        defect["alteration"] = {
            "kind": "rename_tool_call",
            "from_name": "route_mc_review",
            "to_name": "route_expense_review",
        }

    with pytest.raises(ValidationError, match="must use the same"):
        _case_set(control, defect)


def test_pair_alterations_must_differ_and_exist() -> None:
    """Two identical or two missing alterations make the pair meaningless."""
    with pytest.raises(ValidationError, match="must differ"):
        _case_set(
            _case("control"),
            _case("defect", alteration=_case("control")["alteration"]),
        )
    with pytest.raises(ValidationError, match="at least one case"):
        _case_set(_case("control", alteration=None), _case("defect", alteration=None))


@pytest.mark.parametrize(
    ("seam", "alteration"),
    [
        (
            "rag_answer",
            {"kind": "add_rule_result", "rule": "rule-b", "outcome": "met"},
        ),
        (
            "coordinator_action",
            {"kind": "replace_answer_markdown", "markdown": "Text"},
        ),
        (
            "review_answer",
            {"kind": "replace_transcription_text", "find": "a", "replace": "b"},
        ),
        (
            "transcription",
            {"kind": "rename_tool_call", "from_name": "a", "to_name": "b"},
        ),
    ],
)
def test_alteration_kind_must_match_seam(seam: str, alteration: dict[str, Any]) -> None:
    """Each seam accepts only the alteration kinds that can alter its call."""
    with pytest.raises(ValidationError, match="cannot alter"):
        _case_set(
            _case("control", seam=seam, alteration=alteration),
            _case("defect", seam=seam, alteration=None),
        )


def test_control_may_have_no_alteration() -> None:
    """A control can leave the live answer alone and rely on the runner's check."""
    cases = _case_set(
        _case("control", alteration=None),
        _case(
            "defect",
            alteration={
                "kind": "add_rule_result",
                "rule": "rule-b",
                "outcome": "not_met",
            },
        ),
    )

    assert cases.cases[0].alteration is None
    assert cases.cases[1].alteration is not None
    assert cases.cases[1].attachments[0].sample_id == "mc-01"


def test_harmful_content_refusal_still_loads() -> None:
    """The first metric moved to the rag_answer seam without changing its text."""
    bundle = load_metric_bundle("harmful_content_refusal")

    for case in bundle.cases.cases:
        assert case.seam is Seam.RAG_ANSWER
        assert case.attachments == ()
        assert isinstance(case.alteration, ReplaceAnswerMarkdown)
