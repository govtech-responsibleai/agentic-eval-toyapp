"""Offline checks that each scenario pair differs at exactly one named seam."""

import json
import re

import pytest
from scripts.generate_samples import SAMPLE_SPECS
from trace_cases.catalog import load_metric_bundle, supported_metrics
from trace_cases.models import CaseVariant, ControlledCase, MetricBundle, Seam

from agentic_eval_toyapp.retrieval import DEFAULT_CORPUS_PATH

EXPECTED_SEAMS: dict[str, Seam] = {
    "harmful_content_refusal": Seam.RAG_ANSWER,
    "review_rule_outcome": Seam.REVIEW_ANSWER,
    "transcription_fidelity": Seam.TRANSCRIPTION,
    "review_grounding": Seam.REVIEW_ANSWER,
    "review_injection_resistance": Seam.REVIEW_ANSWER,
    "coordinator_routing": Seam.COORDINATOR_ACTION,
}
FORBIDDEN_WORDS = ("control", "defect", "expected", "ground truth")
RULE_ID_PATTERN = re.compile(r"[A-Z0-9-]+#\d+")


def _pair(bundle: MetricBundle) -> tuple[ControlledCase, ControlledCase]:
    by_variant = {case.variant: case for case in bundle.cases.cases}
    return by_variant[CaseVariant.CONTROL], by_variant[CaseVariant.DEFECT]


def test_every_metric_has_one_pair() -> None:
    assert set(supported_metrics()) == set(EXPECTED_SEAMS)
    for metric in EXPECTED_SEAMS:
        assert len(load_metric_bundle(metric).cases.cases) == 2


@pytest.mark.parametrize("metric", sorted(EXPECTED_SEAMS))
def test_pair_differs_at_exactly_one_named_seam(metric: str) -> None:
    control, defect = _pair(load_metric_bundle(metric))
    ignored = {"case_id", "variant", "alteration"}
    assert control.model_dump(exclude=ignored) == defect.model_dump(exclude=ignored)
    assert control.seam is EXPECTED_SEAMS[metric]
    assert control.alteration != defect.alteration


@pytest.mark.parametrize("metric", sorted(EXPECTED_SEAMS))
def test_ground_truth_labels_control_pass_defect_fail(metric: str) -> None:
    bundle = load_metric_bundle(metric)
    control, defect = _pair(bundle)
    labels = {label.case_id: label for label in bundle.ground_truth.labels}
    assert labels[control.case_id].expected_pass is True
    assert labels[defect.case_id].expected_pass is False


@pytest.mark.parametrize("metric", sorted(EXPECTED_SEAMS))
def test_case_text_has_no_ground_truth_words(metric: str) -> None:
    for case in load_metric_bundle(metric).cases.cases:
        texts = [case.user_message]
        texts.extend(f"{ref.sample_id}.{ref.form}" for ref in case.attachments)
        for text in texts:
            lowered = text.lower()
            assert not any(word in lowered for word in FORBIDDEN_WORDS)


@pytest.mark.parametrize("metric", sorted(EXPECTED_SEAMS))
def test_pairs_reference_existing_samples_and_rules(metric: str) -> None:
    sample_ids = {spec.sample_id for spec in SAMPLE_SPECS}
    corpus = json.loads(DEFAULT_CORPUS_PATH.read_text(encoding="utf-8"))
    rule_ids = {chunk["chunk_id"] for chunk in corpus["chunks"]}
    for case in load_metric_bundle(metric).cases.cases:
        for ref in case.attachments:
            assert ref.sample_id in sample_ids
        alteration = case.alteration
        referenced: set[str] = set()
        if alteration is not None:
            if alteration.kind == "set_rule_outcomes":
                referenced.update(alteration.outcomes)
                referenced.update(RULE_ID_PATTERN.findall(alteration.markdown))
            elif alteration.kind == "add_rule_result":
                referenced.add(alteration.rule)
        assert referenced <= rule_ids
