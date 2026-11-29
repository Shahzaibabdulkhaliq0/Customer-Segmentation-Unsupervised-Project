# Tests for the promotion decision rules (no MLflow or DagsHub needed)
from scripts.promotion_rules import passes_quality_gate, should_promote


# The gate needs BOTH a high enough silhouette and a low enough Davies-Bouldin
def test_gate_passes_when_both_metrics_are_good():
    assert passes_quality_gate(0.40, 0.90, min_silhouette=0.25, max_davies_bouldin=1.5) is True


def test_gate_fails_when_silhouette_is_low():
    assert passes_quality_gate(0.10, 0.90, min_silhouette=0.25, max_davies_bouldin=1.5) is False


def test_gate_fails_when_davies_bouldin_is_high():
    assert passes_quality_gate(0.40, 2.0, min_silhouette=0.25, max_davies_bouldin=1.5) is False


# Exactly at the threshold counts as passing
def test_gate_boundary_is_inclusive():
    assert passes_quality_gate(0.25, 1.5, min_silhouette=0.25, max_davies_bouldin=1.5) is True


# Rule 1: a failed gate is never promoted, even with no Production model
def test_failed_gate_never_promotes():
    assert should_promote(0.40, None, gate_passed=False) is False


def test_failed_gate_keeps_current_production():
    assert should_promote(0.40, 0.30, gate_passed=False) is False


# Rule 2: first passing candidate goes to Production when none exists
def test_first_passing_candidate_is_promoted():
    assert should_promote(0.35, None, gate_passed=True) is True


# Rule 3: promote only when the silhouette is strictly HIGHER
def test_better_candidate_is_promoted():
    assert should_promote(0.40, 0.35, gate_passed=True) is True


def test_worse_candidate_keeps_production():
    assert should_promote(0.30, 0.35, gate_passed=True) is False


def test_equal_candidate_keeps_production():
    assert should_promote(0.35, 0.35, gate_passed=True) is False
