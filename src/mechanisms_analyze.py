from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from common import PROCESSED_DIR, REPORTS_DIR, ensure_project_dirs, save_json, zscore


def fit_ols(df: pd.DataFrame, y: str, x_cols: list[str], model_name: str) -> tuple[pd.DataFrame, dict[str, float] | None]:
    sample = df[[y, *x_cols]].dropna().copy()
    if sample.empty or len(sample) < max(20, len(x_cols) + 5):
        return pd.DataFrame(), None
    X = sm.add_constant(sample[x_cols], has_constant="add")
    model = sm.OLS(sample[y], X).fit()
    rows = []
    for variable in model.params.index:
        rows.append(
            {
                "model": model_name,
                "dependent": y,
                "variable": variable,
                "coefficient": float(model.params[variable]),
                "p_value": float(model.pvalues[variable]),
                "std_error": float(model.bse[variable]),
                "r_squared": float(model.rsquared),
                "adj_r_squared": float(model.rsquared_adj),
                "sample_n": int(len(sample)),
            }
        )
    return pd.DataFrame(rows), {
        "model": model_name,
        "dependent": y,
        "r_squared": float(model.rsquared),
        "adj_r_squared": float(model.rsquared_adj),
        "sample_n": int(len(sample)),
    }


def fit_standardized(df: pd.DataFrame, y: str, x_cols: list[str], model_name: str) -> pd.DataFrame:
    sample = df[[y, *x_cols]].dropna().copy()
    if sample.empty or len(sample) < max(20, len(x_cols) + 5):
        return pd.DataFrame()
    scaled = sample.copy()
    scaled[y] = zscore(scaled[y])
    for col in x_cols:
        scaled[col] = zscore(scaled[col])
    X = sm.add_constant(scaled[x_cols], has_constant="add")
    model = sm.OLS(scaled[y], X).fit()
    rows = []
    for variable in model.params.index:
        rows.append(
            {
                "model": model_name,
                "dependent": y,
                "variable": variable,
                "std_coefficient": float(model.params[variable]),
                "p_value": float(model.pvalues[variable]),
                "sample_n": int(len(sample)),
                "r_squared": float(model.rsquared),
            }
        )
    return pd.DataFrame(rows)


def person_level_available_columns(path: Path) -> list[str]:
    if not path.exists():
        return []
    df = pd.read_csv(path, nrows=10)
    return df.columns.tolist()


def main() -> None:
    ensure_project_dirs()

    country_path = PROCESSED_DIR / "mechanisms_country.csv"
    if not country_path.exists():
        raise FileNotFoundError("Сначала запустите python src/mechanisms_prepare.py")

    country = pd.read_csv(country_path)
    person_path = PROCESSED_DIR / "mechanisms_person_level.csv"
    person_exists = person_path.exists()

    correlation_rows = []
    for label, col in [
        ("Доход", "log_income"),
        ("Прокси финансового стресса (безработица)", "financial_stress_proxy"),
        ("Прокси свободы выбора", "freedom_control_proxy"),
        ("Прокси здоровья", "health_proxy"),
        ("Прокси социальной поддержки", "social_support_proxy"),
    ]:
        sample = country[["life_satisfaction", col]].dropna()
        if sample.empty:
            continue
        pearson_r, pearson_p = stats.pearsonr(sample[col], sample["life_satisfaction"])
        spearman_r, spearman_p = stats.spearmanr(sample[col], sample["life_satisfaction"])
        correlation_rows.append(
            {
                "factor": label,
                "column": col,
                "sample_n": int(len(sample)),
                "pearson_r": float(pearson_r),
                "pearson_p": float(pearson_p),
                "spearman_r": float(spearman_r),
                "spearman_p": float(spearman_p),
            }
        )
    correlations = pd.DataFrame(correlation_rows).sort_values("spearman_r", ascending=False)
    correlations.to_csv(REPORTS_DIR / "mechanisms_correlation_table.csv", index=False)

    model_frames = []
    summaries = []
    std_frames = []
    model_specs = [
        ("income_to_life", "life_satisfaction", ["log_income"]),
        ("income_to_financial_stress", "financial_stress_proxy", ["log_income"]),
        ("stress_to_life", "life_satisfaction", ["financial_stress_proxy"]),
        ("income_and_stress_to_life", "life_satisfaction", ["log_income", "financial_stress_proxy"]),
        ("income_to_control", "freedom_control_proxy", ["log_income"]),
        ("control_to_life", "life_satisfaction", ["freedom_control_proxy"]),
        ("income_and_control_to_life", "life_satisfaction", ["log_income", "freedom_control_proxy"]),
        ("income_to_health", "health_proxy", ["log_income"]),
        ("health_to_life", "life_satisfaction", ["health_proxy"]),
        ("income_and_health_to_life", "life_satisfaction", ["log_income", "health_proxy"]),
        ("full_proxy_model", "life_satisfaction", ["log_income", "financial_stress_proxy", "freedom_control_proxy", "health_proxy"]),
    ]
    for model_name, y, x_cols in model_specs:
        frame, summary = fit_ols(country, y, x_cols, model_name)
        if not frame.empty:
            model_frames.append(frame)
            std_frame = fit_standardized(country, y, x_cols, model_name)
            if not std_frame.empty:
                std_frames.append(std_frame)
        if summary:
            summaries.append(summary)

    results = pd.concat(model_frames, ignore_index=True) if model_frames else pd.DataFrame()
    results.to_csv(REPORTS_DIR / "mechanisms_model_results.csv", index=False)

    std_results = pd.concat(std_frames, ignore_index=True) if std_frames else pd.DataFrame()
    std_results.to_csv(REPORTS_DIR / "mechanisms_standardized_results.csv", index=False)

    summary_df = pd.DataFrame(summaries)
    summary_df.to_csv(REPORTS_DIR / "mechanisms_model_summary.csv", index=False)

    group_rows = []
    for row in sorted(country["income_group_4"].dropna().unique().tolist()):
        sample = country[country["income_group_4"] == row][["life_satisfaction", "log_income"]].dropna()
        if len(sample) < 8:
            continue
        model = sm.OLS(sample["life_satisfaction"], sm.add_constant(sample[["log_income"]], has_constant="add")).fit()
        group_rows.append(
            {
                "income_group_4": row,
                "sample_n": int(len(sample)),
                "log_income_slope": float(model.params["log_income"]),
                "r_squared": float(model.rsquared),
                "mean_life_satisfaction": float(sample["life_satisfaction"].mean()),
                "mean_log_income": float(sample["log_income"].mean()),
            }
        )
    income_group_effects = pd.DataFrame(group_rows)
    income_group_effects.to_csv(REPORTS_DIR / "mechanisms_income_group_effects.csv", index=False)

    path_rows = []
    for source, target, model_name, variable in [
        ("Доход", "Финансовый стресс (прокси)", "income_to_financial_stress", "log_income"),
        ("Доход", "Контроль / свобода (прокси)", "income_to_control", "log_income"),
        ("Доход", "Здоровье (прокси)", "income_to_health", "log_income"),
        ("Финансовый стресс (прокси)", "Удовлетворенность жизнью", "stress_to_life", "financial_stress_proxy"),
        ("Контроль / свобода (прокси)", "Удовлетворенность жизнью", "control_to_life", "freedom_control_proxy"),
        ("Здоровье (прокси)", "Удовлетворенность жизнью", "health_to_life", "health_proxy"),
        ("Доход", "Удовлетворенность жизнью", "income_to_life", "log_income"),
    ]:
        row = results[(results["model"] == model_name) & (results["variable"] == variable)]
        if row.empty:
            continue
        match = row.iloc[0]
        path_rows.append(
            {
                "source": source,
                "target": target,
                "model": model_name,
                "coefficient": float(match["coefficient"]),
                "p_value": float(match["p_value"]),
                "sample_n": int(match["sample_n"]),
            }
        )
    path_df = pd.DataFrame(path_rows)
    path_df.to_csv(REPORTS_DIR / "mechanisms_path_summary.csv", index=False)

    shrink_rows = []
    for variable in ["log_income"]:
        income_only = results[(results["model"] == "income_to_life") & (results["variable"] == variable)]
        income_stress = results[(results["model"] == "income_and_stress_to_life") & (results["variable"] == variable)]
        income_control = results[(results["model"] == "income_and_control_to_life") & (results["variable"] == variable)]
        income_health = results[(results["model"] == "income_and_health_to_life") & (results["variable"] == variable)]
        for label, frame in [
            ("Только доход", income_only),
            ("Доход + стресс", income_stress),
            ("Доход + контроль", income_control),
            ("Доход + здоровье", income_health),
        ]:
            if frame.empty:
                continue
            shrink_rows.append(
                {
                    "scenario": label,
                    "income_coefficient": float(frame.iloc[0]["coefficient"]),
                    "income_p_value": float(frame.iloc[0]["p_value"]),
                    "r_squared": float(frame.iloc[0]["r_squared"]),
                    "sample_n": int(frame.iloc[0]["sample_n"]),
                }
            )
    pd.DataFrame(shrink_rows).to_csv(REPORTS_DIR / "mechanisms_before_after_controls.csv", index=False)

    person_summary = {
        "person_level_detected": person_exists,
        "person_level_available_columns": person_level_available_columns(person_path) if person_exists else [],
        "note": (
            "Person-level file was detected and lightly harmonized."
            if person_exists
            else "No person-level file was detected. Current mechanism layer therefore relies on country-level proxies."
        ),
    }
    save_json(REPORTS_DIR / "person_level_detection_summary.json", person_summary)

    save_json(
        REPORTS_DIR / "mechanisms_analysis_summary.json",
        {
            "country_rows": int(len(country)),
            "person_level_detected": person_exists,
            "top_country_proxy_factor": correlations.iloc[0]["factor"] if not correlations.empty else None,
            "full_proxy_model_r2": float(summary_df.loc[summary_df["model"] == "full_proxy_model", "r_squared"].iloc[0])
            if not summary_df[summary_df["model"] == "full_proxy_model"].empty
            else None,
            "country_level_only_warning": not person_exists,
        },
    )
    print("Mechanisms analysis complete.")


if __name__ == "__main__":
    main()
