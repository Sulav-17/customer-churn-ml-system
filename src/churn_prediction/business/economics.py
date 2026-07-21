"""Business-value evaluation for customer retention campaigns."""

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from sklearn.metrics import confusion_matrix


@dataclass(frozen=True)
class CampaignAssumptions:
    """Store configurable retention campaign assumptions."""

    value_horizon_months: int = 12
    retention_success_rate: float = 0.25
    contact_cost_per_target: float = 5.0
    expected_incentive_cost_per_target: float = 40.0
    gross_margin_rate: float = 0.70

    def __post_init__(self) -> None:
        """Validate all campaign assumptions."""

        if self.value_horizon_months <= 0:
            raise ValueError(
                "value_horizon_months must be greater than zero."
            )

        if not 0 <= self.retention_success_rate <= 1:
            raise ValueError(
                "retention_success_rate must be between 0 and 1."
            )

        if self.contact_cost_per_target < 0:
            raise ValueError(
                "contact_cost_per_target cannot be negative."
            )

        if self.expected_incentive_cost_per_target < 0:
            raise ValueError(
                "expected_incentive_cost_per_target cannot be negative."
            )

        if not 0 < self.gross_margin_rate <= 1:
            raise ValueError(
                "gross_margin_rate must be greater than 0 and at most 1."
            )

    @property
    def cost_per_target(self) -> float:
        """Return the total expected cost for each targeted customer."""

        return (
            self.contact_cost_per_target
            + self.expected_incentive_cost_per_target
        )


@dataclass(frozen=True)
class ThresholdBusinessMetrics:
    """Store business results for one probability threshold."""

    threshold: float
    targeted_customers: int
    target_rate: float
    true_negatives: int
    false_positives: int
    false_negatives: int
    true_positives: int
    precision: float
    recall: float
    total_revenue_at_risk: float
    targeted_revenue_at_risk: float
    revenue_at_risk_capture_rate: float
    expected_retained_customers: float
    expected_retained_value: float
    campaign_cost: float
    net_value: float
    roi: float

    def to_dict(self) -> dict[str, float | int]:
        """Convert business metrics into a dictionary."""

        return asdict(self)


def evaluate_campaign_threshold(
    probabilities: ArrayLike,
    target: ArrayLike,
    monthly_charges: ArrayLike,
    threshold: float,
    assumptions: CampaignAssumptions,
) -> ThresholdBusinessMetrics:
    """Evaluate one campaign threshold using labelled customer data."""

    if not 0 < threshold < 1:
        raise ValueError(
            "threshold must be between 0 and 1."
        )

    (
        probability_values,
        target_values,
        charge_values,
    ) = _validate_customer_inputs(
        probabilities=probabilities,
        target=target,
        monthly_charges=monthly_charges,
    )

    predictions = (
        probability_values >= threshold
    ).astype(np.int64)

    (
        true_negatives,
        false_positives,
        false_negatives,
        true_positives,
    ) = confusion_matrix(
        target_values,
        predictions,
        labels=[0, 1],
    ).ravel()

    targeted_mask = predictions == 1

    targeted_customers = int(
        targeted_mask.sum()
    )

    customer_count = len(target_values)

    target_rate = (
        targeted_customers / customer_count
    )

    precision_denominator = (
        true_positives + false_positives
    )

    precision = (
        float(
            true_positives
            / precision_denominator
        )
        if precision_denominator
        else 0.0
    )

    recall_denominator = (
        true_positives + false_negatives
    )

    recall = (
        float(
            true_positives
            / recall_denominator
        )
        if recall_denominator
        else 0.0
    )

    customer_revenue_at_risk = (
        probability_values
        * charge_values
        * assumptions.value_horizon_months
    )

    total_revenue_at_risk = float(
        customer_revenue_at_risk.sum()
    )

    targeted_revenue_at_risk = float(
        customer_revenue_at_risk[
            targeted_mask
        ].sum()
    )

    revenue_at_risk_capture_rate = (
        targeted_revenue_at_risk
        / total_revenue_at_risk
        if total_revenue_at_risk > 0
        else 0.0
    )

    targeted_churner_mask = (
        targeted_mask
        & (target_values == 1)
    )

    expected_retained_customers = (
        float(true_positives)
        * assumptions.retention_success_rate
    )

    targeted_churner_value = float(
        (
            charge_values[
                targeted_churner_mask
            ]
            * assumptions.value_horizon_months
            * assumptions.gross_margin_rate
        ).sum()
    )

    expected_retained_value = (
        targeted_churner_value
        * assumptions.retention_success_rate
    )

    campaign_cost = (
        targeted_customers
        * assumptions.cost_per_target
    )

    net_value = (
        expected_retained_value
        - campaign_cost
    )

    roi = (
        net_value / campaign_cost
        if campaign_cost > 0
        else 0.0
    )

    return ThresholdBusinessMetrics(
        threshold=threshold,
        targeted_customers=targeted_customers,
        target_rate=float(target_rate),
        true_negatives=int(true_negatives),
        false_positives=int(false_positives),
        false_negatives=int(false_negatives),
        true_positives=int(true_positives),
        precision=precision,
        recall=recall,
        total_revenue_at_risk=total_revenue_at_risk,
        targeted_revenue_at_risk=targeted_revenue_at_risk,
        revenue_at_risk_capture_rate=float(
            revenue_at_risk_capture_rate
        ),
        expected_retained_customers=(
            expected_retained_customers
        ),
        expected_retained_value=float(
            expected_retained_value
        ),
        campaign_cost=float(campaign_cost),
        net_value=float(net_value),
        roi=float(roi),
    )


def build_threshold_business_table(
    probabilities: ArrayLike,
    target: ArrayLike,
    monthly_charges: ArrayLike,
    assumptions: CampaignAssumptions,
    thresholds: ArrayLike | None = None,
) -> pd.DataFrame:
    """Evaluate a range of possible campaign thresholds."""

    threshold_values = np.asarray(
        (
            thresholds
            if thresholds is not None
            else np.arange(
                0.10,
                0.91,
                0.05,
            )
        ),
        dtype=np.float64,
    ).reshape(-1)

    if len(threshold_values) == 0:
        raise ValueError(
            "At least one threshold is required."
        )

    results = [
        evaluate_campaign_threshold(
            probabilities=probabilities,
            target=target,
            monthly_charges=monthly_charges,
            threshold=round(
                float(threshold),
                4,
            ),
            assumptions=assumptions,
        ).to_dict()
        for threshold in threshold_values
    ]

    return pd.DataFrame(results).sort_values(
        by="threshold",
        ascending=True,
    ).reset_index(drop=True)

def select_business_threshold(
    results: pd.DataFrame,
    minimum_recall: float = 0.0,
    maximum_target_rate: float = 1.0,
) -> pd.Series:
    """Select the threshold with the highest expected net value."""

    if not 0 <= minimum_recall <= 1:
        raise ValueError(
            "minimum_recall must be between 0 and 1."
        )

    if not 0 <= maximum_target_rate <= 1:
        raise ValueError(
            "maximum_target_rate must be between 0 and 1."
        )

    required_columns = {
        "threshold",
        "target_rate",
        "recall",
        "revenue_at_risk_capture_rate",
        "net_value",
        "roi",
    }

    missing_columns = required_columns.difference(
        results.columns
    )

    if missing_columns:
        missing_text = ", ".join(
            sorted(missing_columns)
        )

        raise ValueError(
            f"Threshold results are missing columns: {missing_text}"
        )

    if results.empty:
        raise ValueError(
            "Threshold results cannot be empty."
        )

    eligible_results = results.loc[
        (
            results["recall"]
            >= minimum_recall
        )
        & (
            results["target_rate"]
            <= maximum_target_rate
        )
    ].copy()

    if eligible_results.empty:
        raise ValueError(
            "No threshold satisfies the supplied business constraints."
        )

    ranked_results = eligible_results.sort_values(
        by=[
            "net_value",
            "roi",
            "revenue_at_risk_capture_rate",
            "threshold",
        ],
        ascending=[
            False,
            False,
            False,
            False,
        ],
    )

    return ranked_results.iloc[0].copy()


def _validate_customer_inputs(
    probabilities: ArrayLike,
    target: ArrayLike,
    monthly_charges: ArrayLike,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.int64],
    NDArray[np.float64],
]:
    """Validate and normalize business-evaluation inputs."""

    probability_values = np.asarray(
        probabilities,
        dtype=np.float64,
    ).reshape(-1)

    raw_target_values = np.asarray(
        target,
    ).reshape(-1)

    charge_values = np.asarray(
        monthly_charges,
        dtype=np.float64,
    ).reshape(-1)

    lengths = {
        len(probability_values),
        len(raw_target_values),
        len(charge_values),
    }

    if len(lengths) != 1:
        raise ValueError(
            "Probabilities, target, and monthly charges "
            "must contain the same number of rows."
        )

    if len(probability_values) == 0:
        raise ValueError(
            "Business evaluation requires at least one customer."
        )

    if not np.isfinite(
        probability_values
    ).all():
        raise ValueError(
            "Probabilities must contain only finite values."
        )

    if (
        (probability_values < 0).any()
        or (probability_values > 1).any()
    ):
        raise ValueError(
            "Probabilities must be between 0 and 1."
        )

    if not np.isin(
        raw_target_values,
        [0, 1],
    ).all():
        raise ValueError(
            "Target must contain only 0 and 1."
        )

    if not np.isfinite(
        charge_values
    ).all():
        raise ValueError(
            "Monthly charges must contain only finite values."
        )

    if (charge_values < 0).any():
        raise ValueError(
            "Monthly charges cannot be negative."
        )

    target_values = raw_target_values.astype(
        np.int64
    )

    return (
        probability_values,
        target_values,
        charge_values,
    )