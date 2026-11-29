"""Original RQ3 source reconciliation, no invented valid-paper variants."""
from experiments.gpu.reconcile_variants import audit_source_variants, markdown


def test_source_reconciliation_does_not_guess_paper_subset():
    r = audit_source_variants()
    assert r["model_count"] == 12
    assert r["total_prepared_inputs"] == 546
    assert r["ancestor_inputs"] == 12
    assert r["prepared_mutation_inputs"] == 534
    assert r["generated_without_error"] == 534
    assert r["generator_flagged_failed"] == 0
    assert r["unexplained_count_difference"] == 16
    assert r["previous_count_source_selection_verified"] is False
    assert "No flag" in markdown(r)
