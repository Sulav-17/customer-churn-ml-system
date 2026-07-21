"""Tests for retention campaign economics."""

import numpy as np
import pandas as pd
import pytest

from churn_prediction.business.economics import (
    CampaignAssumptions,
    build_threshold_business_table,
    evaluate_campaign_threshold,
    select_business_threshold,
)


@pytest.mark.parametrize(
    ("field_name", "field_value"),
    [
        ("value_horizon_months", 0),
        ("retention_success_rate", 1.20),
        ("contact_cost_per_target", -1.0),
        (
            "expected_incentive_cost_per_target",
            -1.0,
        ),
        ("gross_margin_rate", 0.0),
    ],
)
def test_campaign_assumptions_reject_invalid_values(
    field_name: str,
    field_value: float,
) -> None:
    """Campaign assumptions should reject impossible values."""

    arguments: dict[str, float | int] = {
        "value_horizon_months": 12,
        "retention_success_rate": 0.25,
        "contact_cost_per_target": 5.0,
        "expected_incentive_cost_per_target": 40.0,
        "gross_margin_rate": 0.70,
    }

    arguments[field_name] = field_value

    with pytest.raises(ValueError):
        CampaignAssumptions(**arguments)


def test_campaign_assumptions_calculate_cost_per_target() -> None:
    """Contact and incentive costs should be combined."""

    assumptions = CampaignAssumptions(
        contact_cost_per_target=5.0,
        expected_incentive_cost_per_target=15.0,
    )

    assert assumptions.cost_per_target == pytest.approx(
        20.0
    )


def test_evaluate_campaign_threshold_calculates_metrics() -> None:
    """Campaign evaluation should calculate expected value and ROI."""

    assumptions = CampaignAssumptions(
        value_horizon_months=12,
        retention_success_rate=0.25,
        contact_cost_per_target=5.0,
        expected_incentive_cost_per_target=15.0,
        gross_margin_rate=0.50,
    )

    probabilities = np.asarray(
        [0.90, 0.80, 0.60, 0.20]
    )
    target = np.asarray(
        [1, 0, 1, 0]
    )
    monthly_charges = np.asarray(
        [100.0, 80.0, 50.0, 30.0]
    )

    metrics = evaluate_campaign_threshold(
        probabilities=probabilities,
        target=target,
        monthly_charges=monthly_charges,
        threshold=0.50,
        assumptions=assumptions,
    )

    assert metrics.targeted_customers == 3
    assert metrics.target_rate == pytest.approx(
        0.75
    )

    assert metrics.true_positives == 2
    assert metrics.false_positives == 1
    assert metrics.false_negatives == 0
    assert metrics.true_negatives == 1

    assert metrics.precision == pytest.approx(
        2 / 3
    )
    assert metrics.recall == pytest.approx(
        1.0
    )

    assert metrics.total_revenue_at_risk == pytest.approx(
        2_280.0
    )

    assert metrics.targeted_revenue_at_risk == pytest.approx(
        2_208.0
    )

    assert metrics.expected_retained_customers == pytest.approx(
        0.50
    )

    assert metrics.expected_retained_value == pytest.approx(
        225.0
    )

    assert metrics.campaign_cost == pytest.approx(
        60.0
    )

    assert metrics.net_value == pytest.approx(
        165.0
    )

    assert metrics.roi == pytest.approx(
        2.75
    )


def test_threshold_table_is_sorted() -> None:
    """Threshold comparison rows should be ordered by threshold."""

    assumptions = CampaignAssumptions()

    results = build_threshold_business_table(
        probabilities=np.asarray(
            [0.10, 0.40, 0.70, 0.90]
        ),
        target=np.asarray(
            [0, 0, 1, 1]
        ),
        monthly_charges=np.asarray(
            [50.0, 60.0, 70.0, 80.0]
        ),
        assumptions=assumptions,
        thresholds=np.asarray(
            [0.75, 0.25, 0.50]
        ),
    )

    assert results["threshold"].tolist() == [
        0.25,
        0.50,
        0.75,
    ]


def test_business_evaluation_rejects_mismatched_lengths() -> None:
    """All customer-level inputs must have equal lengths."""

    with pytest.raises(
        ValueError,
        match="same number of rows",
    ):
        evaluate_campaign_threshold(
            probabilities=np.asarray(
                [0.20, 0.80]
            ),
            target=np.asarray(
                [0, 1]
            ),
            monthly_charges=np.asarray(
                [50.0]
            ),
            threshold=0.50,
            assumptions=CampaignAssumptions(),
        )


def test_business_evaluation_rejects_invalid_probabilities() -> None:
    """Churn probabilities must stay between zero and one."""

    with pytest.raises(
        ValueError,
        match="between 0 and 1",
    ):
        evaluate_campaign_threshold(
            probabilities=np.asarray(
                [0.20, 1.20]
            ),
            target=np.asarray(
                [0, 1]
            ),
            monthly_charges=np.asarray(
                [50.0, 80.0]
            ),
            threshold=0.50,
            assumptions=CampaignAssumptions(),
        )


def test_business_evaluation_rejects_invalid_threshold() -> None:
    """Campaign threshold must be between zero and one."""

    with pytest.raises(
        ValueError,
        match="threshold must be between 0 and 1",
    ):
        evaluate_campaign_threshold(
            probabilities=np.asarray(
                [0.20, 0.80]
            ),
            target=np.asarray(
                [0, 1]
            ),
            monthly_charges=np.asarray(
                [50.0, 80.0]
            ),
            threshold=1.0,
            assumptions=CampaignAssumptions(),
        )

def test_select_business_threshold_uses_highest_net_value() -> None:
    """The most profitable eligible threshold should be selected."""

    results = pd.DataFrame(
        {
            "threshold": [0.30, 0.50, 0.70],
            "target_rate": [0.60, 0.40, 0.20],
            "recall": [0.90, 0.75, 0.50],
            "revenue_at_risk_capture_rate": [
                0.95,
                0.80,
                0.55,
            ],
            "net_value": [
                100.0,
                150.0,
                120.0,
            ],
            "roi": [
                0.50,
                1.20,
                1.50,
            ],
        }
    )

    selected = select_business_threshold(
        results
    )

    assert selected["threshold"] == pytest.approx(
        0.50
    )

    assert selected["net_value"] == pytest.approx(
        150.0
    )


def test_select_business_threshold_applies_constraints() -> None:
    """Recall and campaign-capacity limits should be enforced."""

    results = pd.DataFrame(
        {
            "threshold": [0.30, 0.50, 0.70],
            "target_rate": [0.60, 0.40, 0.20],
            "recall": [0.90, 0.75, 0.50],
            "revenue_at_risk_capture_rate": [
                0.95,
                0.80,
                0.55,
            ],
            "net_value": [
                100.0,
                150.0,
                120.0,
            ],
            "roi": [
                0.50,
                1.20,
                1.50,
            ],
        }
    )

    selected = select_business_threshold(
        results=results,
        minimum_recall=0.80,
        maximum_target_rate=0.70,
    )

    assert selected["threshold"] == pytest.approx(
        0.30
    )


def test_select_business_threshold_rejects_missing_columns() -> None:
    """Selection requires the complete business result schema."""

    incomplete_results = pd.DataFrame(
        {
            "threshold": [0.50],
            "net_value": [100.0],
        }
    )

    with pytest.raises(
        ValueError,
        match="missing columns",
    ):
        select_business_threshold(
            incomplete_results
        )


def test_select_business_threshold_rejects_no_candidates() -> None:
    """An impossible business constraint should fail clearly."""

    results = pd.DataFrame(
        {
            "threshold": [0.30, 0.50],
            "target_rate": [0.60, 0.40],
            "recall": [0.80, 0.70],
            "revenue_at_risk_capture_rate": [
                0.90,
                0.75,
            ],
            "net_value": [
                100.0,
                150.0,
            ],
            "roi": [
                0.50,
                1.20,
            ],
        }
    )

    with pytest.raises(
        ValueError,
        match="No threshold satisfies",
    ):
        select_business_threshold(
            results=results,
            minimum_recall=0.95,
        )