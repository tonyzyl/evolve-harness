import pytest

from evolve_harness.ml.training import TrainingExposure


def test_exposure_checks_all_batch_factors_and_restored_progress():
    # Two ranks, each accumulating four microbatches of three examples.
    plan = TrainingExposure(2, 3, 4, 5, 120)
    assert plan.effective_batch == 24 and plan.planned_examples == 120
    plan.check_progress(3, 72)
    plan.check_progress(5, 120)
    with pytest.raises(ValueError, match="exceeds cap"):
        TrainingExposure(2, 3, 4, 5, 119)
    with pytest.raises(ValueError, match="inconsistent"):
        plan.check_progress(3, 36)  # rank-local exposure is not the global counter
    with pytest.raises(ValueError, match="outside"):
        plan.check_progress(6, 144)
