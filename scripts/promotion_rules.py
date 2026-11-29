# Pure decision rules for promotion. No MLflow calls here, so they are easy to test.


def passes_quality_gate(silhouette, davies_bouldin, min_silhouette, max_davies_bouldin):
    # A candidate must meet BOTH limits (inclusive):
    # silhouette high enough (higher is better) AND Davies-Bouldin low enough (lower is better)
    return silhouette >= min_silhouette and davies_bouldin <= max_davies_bouldin


def should_promote(candidate_silhouette, production_silhouette, gate_passed):
    # Rule 1: a candidate that fails the quality gate is never promoted
    if not gate_passed:
        return False

    # Rule 2: if there is no Production model yet, the first passing candidate is promoted
    if production_silhouette is None:
        return True

    # Rule 3: promote only if strictly better (higher silhouette).
    # Equal scores keep the current Production model (no pointless swap).
    return candidate_silhouette > production_silhouette
