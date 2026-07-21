import json
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px

from churn_prediction.analysis.profile import build_dataset_profile
from churn_prediction.core.config import PROJECT_ROOT, get_settings
from churn_prediction.data.loader import load_customer_data


def build_category_churn_table(
    data: pd.DataFrame,
    column: str,
) -> pd.DataFrame:
    """Create customer counts and churn rates for a category."""

    table = (
        data.assign(churned=data["Churn"].eq("Yes").astype(int))
        .groupby(column, as_index=False)
        .agg(
            customer_count=("customerID", "count"),
            churn_count=("churned", "sum"),
            churn_rate=("churned", "mean"),
        )
        .sort_values("churn_rate", ascending=False)
        .reset_index(drop=True)
    )

    return table


def write_json_report(
    file_path: Path,
    report: dict[str, Any],
) -> None:
    """Write a report dictionary to a readable JSON file."""

    file_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )


def generate_eda_artifacts(
    data: pd.DataFrame,
    output_directory: str | Path,
) -> dict[str, Path]:
    """Generate reusable EDA tables, summaries, and charts."""

    output_dir = Path(output_directory)
    output_dir.mkdir(parents=True, exist_ok=True)

    profile_path = output_dir / "dataset_profile.json"
    contract_table_path = output_dir / "contract_churn.csv"
    internet_table_path = output_dir / "internet_service_churn.csv"
    payment_table_path = output_dir / "payment_method_churn.csv"

    churn_chart_path = output_dir / "churn_distribution.html"
    tenure_chart_path = output_dir / "tenure_by_churn.html"
    charges_chart_path = output_dir / "monthly_charges_by_churn.html"
    contract_chart_path = output_dir / "contract_churn_rate.html"

    profile = build_dataset_profile(data)
    write_json_report(profile_path, profile)

    contract_table = build_category_churn_table(data, "Contract")
    internet_table = build_category_churn_table(
        data,
        "InternetService",
    )
    payment_table = build_category_churn_table(
        data,
        "PaymentMethod",
    )

    contract_table.to_csv(contract_table_path, index=False)
    internet_table.to_csv(internet_table_path, index=False)
    payment_table.to_csv(payment_table_path, index=False)

    churn_counts = (
        data["Churn"]
        .value_counts()
        .rename_axis("Churn")
        .reset_index(name="Customers")
    )

    churn_chart = px.bar(
        churn_counts,
        x="Churn",
        y="Customers",
        title="Customer Churn Distribution",
        text_auto=True,
    )
    churn_chart.write_html(churn_chart_path)

    tenure_chart = px.histogram(
        data,
        x="tenure",
        color="Churn",
        nbins=30,
        barmode="overlay",
        title="Customer Tenure by Churn Status",
    )
    tenure_chart.write_html(tenure_chart_path)

    charges_chart = px.box(
        data,
        x="Churn",
        y="MonthlyCharges",
        title="Monthly Charges by Churn Status",
    )
    charges_chart.write_html(charges_chart_path)

    contract_chart = px.bar(
        contract_table,
        x="Contract",
        y="churn_rate",
        title="Churn Rate by Contract Type",
        text_auto=".1%",
    )
    contract_chart.update_yaxes(tickformat=".0%")
    contract_chart.write_html(contract_chart_path)

    return {
        "profile": profile_path,
        "contract_table": contract_table_path,
        "internet_table": internet_table_path,
        "payment_table": payment_table_path,
        "churn_chart": churn_chart_path,
        "tenure_chart": tenure_chart_path,
        "charges_chart": charges_chart_path,
        "contract_chart": contract_chart_path,
    }


def main() -> None:
    """Generate EDA artifacts from the configured raw dataset."""

    settings = get_settings()

    data_path = (
        settings.data_dir
        / "raw"
        / "Telco-Customer-Churn.csv"
    )

    output_directory = PROJECT_ROOT / "reports" / "eda"

    data = load_customer_data(data_path)
    artifacts = generate_eda_artifacts(
        data,
        output_directory,
    )

    print("EDA artifacts generated successfully:")

    for name, file_path in artifacts.items():
        print(f"- {name}: {file_path}")


if __name__ == "__main__":
    main()