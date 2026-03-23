from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".matplotlib"))
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


sns.set_theme(style="whitegrid", palette="deep")

MONTH_ORDER = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
]


def load_data(csv_path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path, parse_dates=["date"])
    df = df.rename(columns={"date": "Date"}).sort_values("Date").reset_index(drop=True)
    df["Index Value"] = pd.to_numeric(df["Index Value"], errors="coerce")
    df["No. Stations"] = pd.to_numeric(df["No. Stations"], errors="coerce")
    return df


def prepare_daily_series(df: pd.DataFrame) -> pd.DataFrame:
    observed = df.set_index("Date")["Index Value"].sort_index()
    full_index = pd.date_range(observed.index.min(), observed.index.max(), freq="D")
    daily = observed.reindex(full_index).to_frame(name="Index Value")
    daily["is_missing"] = daily["Index Value"].isna()
    daily["Index Value Filled"] = (
        daily["Index Value"].interpolate(method="time").ffill().bfill()
    )
    daily.index.name = "Date"
    return daily


def detect_abnormal_jumps(df: pd.DataFrame, multiplier: float = 3.0) -> pd.DataFrame:
    ordered = df[["Date", "Index Value"]].dropna().sort_values("Date").copy()
    ordered["Previous Index Value"] = ordered["Index Value"].shift(1)
    ordered["Absolute Change"] = (
        ordered["Index Value"] - ordered["Previous Index Value"]
    ).abs()
    threshold = ordered["Absolute Change"].mean() + multiplier * ordered["Absolute Change"].std()
    abnormal = ordered[ordered["Absolute Change"] > threshold].copy()
    abnormal["Jump Threshold"] = threshold
    return abnormal


def split_prominent_pollutants(df: pd.DataFrame) -> pd.DataFrame:
    exploded = df[["Date", "Prominent Pollutant"]].copy()
    exploded["Prominent Pollutant"] = exploded["Prominent Pollutant"].str.split(",")
    exploded = exploded.explode("Prominent Pollutant")
    exploded["Prominent Pollutant"] = exploded["Prominent Pollutant"].str.strip()
    exploded = exploded.dropna(subset=["Prominent Pollutant"])
    exploded = exploded[exploded["Prominent Pollutant"] != ""]
    return exploded


def run_eda(df: pd.DataFrame, daily: pd.DataFrame, output_root: Path) -> dict[str, Any]:
    figures_dir = output_root / "figures"
    tables_dir = output_root / "tables"

    missing_dates = daily[daily["is_missing"]].reset_index()[["Date"]]
    missing_dates.to_csv(tables_dir / "missing_dates.csv", index=False)

    abnormal_jumps = detect_abnormal_jumps(df)
    abnormal_jumps.to_csv(tables_dir / "abnormal_jumps.csv", index=False)

    fig, axes = plt.subplots(
        2,
        1,
        figsize=(16, 9),
        sharex=True,
        gridspec_kw={"height_ratios": [4, 1]},
    )
    axes[0].plot(
        df["Date"],
        df["Index Value"],
        color="#1f4e79",
        linewidth=1.2,
        label="Observed Index Value",
    )
    axes[0].scatter(
        abnormal_jumps["Date"],
        abnormal_jumps["Index Value"],
        color="#c1121f",
        s=35,
        label="Abnormal day-to-day jumps",
        zorder=3,
    )
    axes[0].set_title("Delhi AQI Index Value Trend With Abnormal Readings")
    axes[0].set_ylabel("Index Value")
    axes[0].legend(loc="upper left")

    if not missing_dates.empty:
        axes[1].vlines(missing_dates["Date"], ymin=0, ymax=1, color="#6c757d", alpha=0.8)
    axes[1].set_title("Missing Dates in the Original Daily Record")
    axes[1].set_ylabel("Missing")
    axes[1].set_yticks([0, 1])
    axes[1].set_yticklabels(["", "Yes"])
    axes[1].set_xlabel("Date")
    plt.tight_layout()
    fig.savefig(figures_dir / "eda_index_trend_missing_abnormal.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    pollutants = split_prominent_pollutants(df)
    top_pollutants = pollutants["Prominent Pollutant"].value_counts().head(6).index.tolist()
    pollutants["Pollutant Group"] = pollutants["Prominent Pollutant"].where(
        pollutants["Prominent Pollutant"].isin(top_pollutants), "Other"
    )
    pollutants["YearMonth"] = pollutants["Date"].dt.to_period("M").dt.to_timestamp()
    monthly_counts = (
        pollutants.groupby(["YearMonth", "Pollutant Group"]).size().unstack(fill_value=0)
    )
    monthly_share = monthly_counts.div(monthly_counts.sum(axis=1), axis=0).fillna(0)
    monthly_share.to_csv(tables_dir / "monthly_pollutant_share.csv")

    fig, ax = plt.subplots(figsize=(16, 7))
    monthly_share.plot.area(ax=ax, linewidth=0)
    ax.set_title("Prominent Pollutant Distribution Over Time")
    ax.set_ylabel("Monthly Share")
    ax.set_xlabel("Month")
    ax.legend(title="Pollutant", loc="upper left", ncol=4)
    plt.tight_layout()
    fig.savefig(figures_dir / "eda_pollutant_distribution_over_time.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    pollutant_frequency = (
        pollutants["Prominent Pollutant"].value_counts().rename_axis("Prominent Pollutant").reset_index(name="Days")
    )
    pollutant_frequency.to_csv(tables_dir / "pollutant_frequency.csv", index=False)

    return {
        "missing_dates": int(len(missing_dates)),
        "abnormal_jumps": int(len(abnormal_jumps)),
        "abnormal_jump_threshold": float(abnormal_jumps["Jump Threshold"].iloc[0]) if not abnormal_jumps.empty else None,
        "missing_station_values": int(df["No. Stations"].isna().sum()),
        "top_pollutants": pollutant_frequency.head(5).to_dict(orient="records"),
    }


def prepare_windowed_features(
    series: pd.Series,
    window_size: int = 7,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for idx in range(window_size, len(series)):
        history = series.iloc[idx - window_size : idx]
        current_date = series.index[idx]
        row: dict[str, Any] = {"Date": current_date, "target": float(series.iloc[idx])}
        for lag in range(1, window_size + 1):
            row[f"lag_{lag}"] = float(history.iloc[-lag])
        row["rolling_mean_7"] = float(history.iloc[-7:].mean())
        row["rolling_std_7"] = float(history.iloc[-7:].std(ddof=0))
        row["month"] = current_date.month
        row["day_of_year"] = current_date.day_of_year
        row["day_of_week"] = current_date.day_of_week
        rows.append(row)
    return pd.DataFrame(rows)


def regression_metrics(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    epsilon = np.finfo(float).eps
    y_true_np = np.asarray(y_true, dtype=float)
    y_pred_np = np.asarray(y_pred, dtype=float)
    return {
        "MAE": float(mean_absolute_error(y_true_np, y_pred_np)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true_np, y_pred_np))),
        "MAPE": float(np.mean(np.abs((y_true_np - y_pred_np) / np.maximum(y_true_np, epsilon))) * 100),
        "R2": float(r2_score(y_true_np, y_pred_np)),
    }


def run_forecasting(
    daily: pd.DataFrame,
    output_root: Path,
    window_size: int = 7,
    test_start: str = "2023-01-01",
) -> dict[str, Any]:
    figures_dir = output_root / "figures"
    tables_dir = output_root / "tables"

    series = daily["Index Value Filled"]
    feature_df = prepare_windowed_features(series, window_size=window_size)
    feature_df.to_csv(tables_dir / "forecast_windowed_dataset.csv", index=False)

    train_df = feature_df[feature_df["Date"] < pd.Timestamp(test_start)].copy()
    test_df = feature_df[feature_df["Date"] >= pd.Timestamp(test_start)].copy()

    feature_columns = [column for column in feature_df.columns if column not in {"Date", "target"}]
    X_train = train_df[feature_columns]
    y_train = train_df["target"]
    X_test = test_df[feature_columns]
    y_test = test_df["target"]

    models = {
        "Naive Baseline (lag_1)": None,
        "Linear Regression": LinearRegression(),
        "Gradient Boosting Regressor": GradientBoostingRegressor(random_state=42),
    }

    metrics_rows: list[dict[str, Any]] = []
    prediction_frames: list[pd.DataFrame] = []
    best_model_name = ""
    best_rmse = float("inf")
    best_predictions: np.ndarray | None = None

    for model_name, model in models.items():
        if model is None:
            predictions = X_test["lag_1"].to_numpy()
        else:
            model.fit(X_train, y_train)
            predictions = model.predict(X_test)

        metric_row = {"Model": model_name, **regression_metrics(y_test, predictions)}
        metrics_rows.append(metric_row)
        prediction_frames.append(
            pd.DataFrame(
                {
                    "Date": test_df["Date"],
                    "Actual": y_test,
                    "Predicted": predictions,
                    "Model": model_name,
                }
            )
        )
        if metric_row["RMSE"] < best_rmse:
            best_rmse = metric_row["RMSE"]
            best_model_name = model_name
            best_predictions = predictions

    metrics_df = pd.DataFrame(metrics_rows).sort_values("RMSE").reset_index(drop=True)
    metrics_df.to_csv(tables_dir / "forecast_metrics.csv", index=False)

    all_predictions = pd.concat(prediction_frames, ignore_index=True)
    all_predictions.to_csv(tables_dir / "forecast_predictions_all_models.csv", index=False)

    best_predictions_df = (
        all_predictions[all_predictions["Model"] == best_model_name]
        .sort_values("Date")
        .reset_index(drop=True)
    )
    best_predictions_df.to_csv(tables_dir / "forecast_best_model_predictions.csv", index=False)

    fig, axes = plt.subplots(2, 1, figsize=(16, 10), gridspec_kw={"height_ratios": [3, 2]})
    axes[0].plot(best_predictions_df["Date"], best_predictions_df["Actual"], label="Actual", color="#1f4e79")
    axes[0].plot(
        best_predictions_df["Date"],
        best_predictions_df["Predicted"],
        label=f"Predicted ({best_model_name})",
        color="#d97706",
        linewidth=1.4,
    )
    axes[0].set_title("Next-Day AQI Forecast: Actual vs Predicted")
    axes[0].set_ylabel("Index Value")
    axes[0].legend(loc="upper left")

    axes[1].scatter(
        best_predictions_df["Actual"],
        best_predictions_df["Predicted"],
        alpha=0.65,
        color="#2a9d8f",
        edgecolor="none",
    )
    min_value = float(min(best_predictions_df["Actual"].min(), best_predictions_df["Predicted"].min()))
    max_value = float(max(best_predictions_df["Actual"].max(), best_predictions_df["Predicted"].max()))
    axes[1].plot([min_value, max_value], [min_value, max_value], color="#c1121f", linestyle="--")
    axes[1].set_title("Prediction Scatter")
    axes[1].set_xlabel("Actual Index Value")
    axes[1].set_ylabel("Predicted Index Value")
    plt.tight_layout()
    fig.savefig(figures_dir / "forecast_actual_vs_predicted.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    assert best_predictions is not None
    return {
        "window_size": window_size,
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "best_model": best_model_name,
        "best_metrics": metrics_df.iloc[0].to_dict(),
    }


def run_clustering(df: pd.DataFrame, output_root: Path) -> dict[str, Any]:
    figures_dir = output_root / "figures"
    tables_dir = output_root / "tables"

    clustering_df = df[["Date", "Index Value"]].dropna().copy()
    model = KMeans(n_clusters=3, n_init=20, random_state=42)
    clustering_df["cluster_id"] = model.fit_predict(clustering_df[["Index Value"]])

    centers = pd.Series(model.cluster_centers_.flatten(), index=range(3))
    ordered_clusters = centers.sort_values().index.tolist()
    cluster_name_map = {
        ordered_clusters[0]: "Low Pollution",
        ordered_clusters[1]: "Medium Pollution",
        ordered_clusters[2]: "High Pollution",
    }
    clustering_df["Cluster"] = clustering_df["cluster_id"].map(cluster_name_map)

    cluster_ranges = (
        clustering_df.groupby("Cluster")["Index Value"]
        .agg(["count", "min", "max", "mean", "median"])
        .rename(columns={"count": "Days", "min": "Min Index", "max": "Max Index", "mean": "Mean Index", "median": "Median Index"})
        .reindex(["Low Pollution", "Medium Pollution", "High Pollution"])
        .reset_index()
    )
    cluster_ranges["Share %"] = cluster_ranges["Days"] / cluster_ranges["Days"].sum() * 100
    cluster_ranges.to_csv(tables_dir / "cluster_ranges.csv", index=False)
    clustering_df[["Date", "Index Value", "Cluster"]].to_csv(tables_dir / "cluster_assignments.csv", index=False)

    fig, axes = plt.subplots(2, 1, figsize=(16, 10), gridspec_kw={"height_ratios": [3, 2]})
    sns.scatterplot(
        data=clustering_df,
        x="Date",
        y="Index Value",
        hue="Cluster",
        hue_order=["Low Pollution", "Medium Pollution", "High Pollution"],
        palette={
            "Low Pollution": "#2a9d8f",
            "Medium Pollution": "#e9c46a",
            "High Pollution": "#d62828",
        },
        s=18,
        ax=axes[0],
    )
    axes[0].set_title("Pollution Clusters Over Time")
    axes[0].set_ylabel("Index Value")
    axes[0].legend(loc="upper left")

    sns.boxplot(
        data=clustering_df,
        x="Cluster",
        y="Index Value",
        hue="Cluster",
        order=["Low Pollution", "Medium Pollution", "High Pollution"],
        palette=["#2a9d8f", "#e9c46a", "#d62828"],
        dodge=False,
        ax=axes[1],
    )
    axes[1].set_title("Cluster Distribution by Index Value")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Index Value")
    if axes[1].legend_ is not None:
        axes[1].legend_.remove()
    plt.tight_layout()
    fig.savefig(figures_dir / "cluster_distribution.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    return {
        "cluster_ranges": cluster_ranges.to_dict(orient="records"),
    }


def categorize_pollution_level(values: pd.Series) -> pd.Series:
    return pd.cut(
        values,
        bins=[-np.inf, 100, 200, np.inf],
        labels=["Clean", "Moderate", "High Pollution"],
    )


def generate_seasonal_insights(df: pd.DataFrame, output_root: Path) -> dict[str, Any]:
    figures_dir = output_root / "figures"
    tables_dir = output_root / "tables"

    monthly_year = (
        df.assign(
            Year=df["Date"].dt.year,
            MonthNumber=df["Date"].dt.month,
            Month=df["Date"].dt.month_name(),
        )
        .groupby(["Year", "MonthNumber", "Month"], as_index=False)["Index Value"]
        .mean()
        .rename(columns={"Index Value": "Monthly Average Index"})
    )
    monthly_year["Category"] = categorize_pollution_level(monthly_year["Monthly Average Index"])
    monthly_year.to_csv(tables_dir / "monthly_average_by_year.csv", index=False)

    monthly_summary = (
        monthly_year.groupby(["MonthNumber", "Month"], as_index=False)
        .agg(
            Average_Index=("Monthly Average Index", "mean"),
            Std_Index=("Monthly Average Index", "std"),
            High_Pollution_Frequency=("Category", lambda values: float((values == "High Pollution").mean())),
        )
        .sort_values("MonthNumber")
    )
    monthly_summary["Category"] = categorize_pollution_level(monthly_summary["Average_Index"])
    monthly_summary["Consistently High"] = (
        (monthly_summary["High_Pollution_Frequency"] >= 0.6)
        & (monthly_summary["Average_Index"] > 200)
    )
    monthly_summary.to_csv(tables_dir / "monthly_summary.csv", index=False)

    fig, ax = plt.subplots(figsize=(16, 7))
    color_map = {
        "Clean": "#2a9d8f",
        "Moderate": "#e9c46a",
        "High Pollution": "#d62828",
    }
    ax.bar(
        monthly_summary["Month"],
        monthly_summary["Average_Index"],
        color=[color_map[category] for category in monthly_summary["Category"]],
        edgecolor=[
            "#1d3557" if is_high else "#ffffff" for is_high in monthly_summary["Consistently High"]
        ],
        linewidth=1.5,
    )
    ax.set_title("Average Monthly AQI Pattern in Delhi (2015-2023)")
    ax.set_ylabel("Average Index Value")
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=45)
    plt.tight_layout()
    fig.savefig(figures_dir / "seasonal_monthly_average_pattern.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    highest_month = monthly_summary.sort_values("Average_Index", ascending=False).iloc[0]
    lowest_month = monthly_summary.sort_values("Average_Index", ascending=True).iloc[0]
    consistent_high_months = monthly_summary[monthly_summary["Consistently High"]]["Month"].tolist()

    if consistent_high_months:
        consistent_text = ", ".join(consistent_high_months)
    else:
        consistent_text = "No month met the consistency threshold"

    insight = (
        f"Delhi shows a strong seasonal pollution cycle. {highest_month['Month']} has the highest "
        f"average AQI ({highest_month['Average_Index']:.1f}), while {lowest_month['Month']} is the "
        f"cleanest month on average ({lowest_month['Average_Index']:.1f}). Consistently high-pollution "
        f"months are: {consistent_text}. Overall, pollution worsens after the monsoon and peaks in "
        "late autumn to winter."
    )
    (output_root / "seasonal_insight.txt").write_text(insight, encoding="utf-8")

    return {
        "consistent_high_months": consistent_high_months,
        "highest_month": highest_month.to_dict(),
        "lowest_month": lowest_month.to_dict(),
        "insight": insight,
    }


def write_summary(
    df: pd.DataFrame,
    eda_results: dict[str, Any],
    forecasting_results: dict[str, Any],
    clustering_results: dict[str, Any],
    seasonal_results: dict[str, Any],
    output_root: Path,
) -> None:
    summary_lines = [
        "# Delhi Air Quality Assignment Summary",
        "",
        "## Dataset",
        f"- Records: {len(df):,}",
        f"- Date range: {df['Date'].min().date()} to {df['Date'].max().date()}",
        f"- Missing dates in the daily timeline: {eda_results['missing_dates']}",
        f"- Missing `No. Stations` values: {eda_results['missing_station_values']}",
        "",
        "## EDA",
        f"- Abnormal day-to-day jumps detected: {eda_results['abnormal_jumps']}",
        f"- Jump threshold used: {eda_results['abnormal_jump_threshold']:.2f}" if eda_results["abnormal_jump_threshold"] else "- Jump threshold used: none",
        "- Most frequent prominent pollutants:",
    ]

    for pollutant in eda_results["top_pollutants"]:
        summary_lines.append(
            f"  - {pollutant['Prominent Pollutant']}: {pollutant['Days']} day-level mentions"
        )

    best_metrics = forecasting_results["best_metrics"]
    summary_lines += [
        "",
        "## Forecasting",
        f"- Window size: {forecasting_results['window_size']} days",
        f"- Train rows: {forecasting_results['train_rows']}",
        f"- Test rows: {forecasting_results['test_rows']}",
        f"- Best model: {forecasting_results['best_model']}",
        f"- MAE: {best_metrics['MAE']:.2f}",
        f"- RMSE: {best_metrics['RMSE']:.2f}",
        f"- MAPE: {best_metrics['MAPE']:.2f}%",
        f"- R2: {best_metrics['R2']:.3f}",
        "",
        "## Clustering",
    ]

    for cluster in clustering_results["cluster_ranges"]:
        summary_lines.append(
            f"- {cluster['Cluster']}: {cluster['Min Index']:.1f} to {cluster['Max Index']:.1f} "
            f"(mean {cluster['Mean Index']:.1f}, {int(cluster['Days'])} days)"
        )

    summary_lines += [
        "",
        "## Seasonal Insight",
        f"- {seasonal_results['insight']}",
        "",
    ]
    (output_root / "summary.md").write_text("\n".join(summary_lines), encoding="utf-8")


def run_pipeline(
    csv_path: str | Path,
    output_root: str | Path,
    window_size: int = 7,
    test_start: str = "2023-01-01",
) -> dict[str, Any]:
    csv_path = Path(csv_path)
    output_root = Path(output_root)
    (output_root / "figures").mkdir(parents=True, exist_ok=True)
    (output_root / "tables").mkdir(parents=True, exist_ok=True)

    df = load_data(csv_path)
    daily = prepare_daily_series(df)

    eda_results = run_eda(df, daily, output_root)
    forecasting_results = run_forecasting(
        daily=daily,
        output_root=output_root,
        window_size=window_size,
        test_start=test_start,
    )
    clustering_results = run_clustering(df, output_root)
    seasonal_results = generate_seasonal_insights(df, output_root)

    summary = {
        "city": str(df["City"].iloc[0]),
        "source_csv": str(csv_path),
        "date_range": {
            "start": str(df["Date"].min().date()),
            "end": str(df["Date"].max().date()),
        },
        "eda": eda_results,
        "forecasting": forecasting_results,
        "clustering": clustering_results,
        "seasonal": seasonal_results,
    }
    write_summary(
        df=df,
        eda_results=eda_results,
        forecasting_results=forecasting_results,
        clustering_results=clustering_results,
        seasonal_results=seasonal_results,
        output_root=output_root,
    )
    (output_root / "results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
