from __future__ import annotations

import json
import math
from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm
from scipy.stats import pearsonr, spearmanr

from common import AMERICA_REGIONS, OECD_CODES, PROCESSED_DIR, REPORTS_DIR, ensure_project_dirs, save_json, zscore


def fit_ols(df: pd.DataFrame, y: str, x_cols: list[str]) -> tuple[sm.regression.linear_model.RegressionResultsWrapper, pd.DataFrame]:
    sample = df[[y, *x_cols]].dropna().copy()
    X = sm.add_constant(sample[x_cols], has_constant="add")
    model = sm.OLS(sample[y], X).fit()
    model.sample_n = len(sample)  # type: ignore[attr-defined]
    return model, sample


def fit_design(sample: pd.DataFrame, y: str, design: pd.DataFrame) -> sm.regression.linear_model.RegressionResultsWrapper:
    model = sm.OLS(sample[y], design).fit()
    model.sample_n = len(sample)  # type: ignore[attr-defined]
    return model


def corr_metrics(x: pd.Series, y: pd.Series) -> dict[str, float]:
    pearson_val, pearson_p = pearsonr(x, y)
    spearman_val, spearman_p = spearmanr(x, y)
    return {
        "pearson_r": float(pearson_val),
        "pearson_p": float(pearson_p),
        "spearman_r": float(spearman_val),
        "spearman_p": float(spearman_p),
    }


def summarize_model(name: str, model: sm.regression.linear_model.RegressionResultsWrapper) -> list[dict[str, float | str]]:
    rows = []
    for variable, coef in model.params.items():
        rows.append(
            {
                "model": name,
                "variable": variable,
                "coefficient": float(coef),
                "p_value": float(model.pvalues.get(variable, np.nan)),
                "std_error": float(model.bse.get(variable, np.nan)),
                "r_squared": float(model.rsquared),
                "adj_r_squared": float(model.rsquared_adj),
                "aic": float(model.aic),
                "bic": float(model.bic),
                "sample_n": int(getattr(model, "sample_n", np.nan)),
            }
        )
    return rows


def standardized_model_summary(df: pd.DataFrame, y: str, x_cols: list[str], name: str) -> tuple[pd.DataFrame, sm.regression.linear_model.RegressionResultsWrapper]:
    sample = df[[y, *x_cols]].dropna().copy()
    sample[y] = zscore(sample[y])
    for col in x_cols:
        sample[col] = zscore(sample[col])
    model, _ = fit_ols(sample, y, x_cols)
    rows = []
    for variable, coef in model.params.items():
        if variable == "const":
            continue
        rows.append(
            {
                "model": name,
                "variable": variable,
                "std_coefficient": float(coef),
                "p_value": float(model.pvalues[variable]),
                "sample_n": int(model.sample_n),  # type: ignore[attr-defined]
                "adj_r_squared": float(model.rsquared_adj),
                "aic": float(model.aic),
                "bic": float(model.bic),
            }
        )
    return pd.DataFrame(rows), model


def regression_inventory(df: pd.DataFrame) -> pd.DataFrame:
    multi_vars = [
        "log_gdp_per_capita",
        "whr_social_support_contribution",
        "whr_healthy_life_contribution",
        "wb_unemployment_rate",
        "whr_freedom_contribution",
        "whr_corruption_contribution",
    ]
    available_multi_vars = [col for col in multi_vars if df[col].notna().sum() > 50]
    regression_rows = []

    model_linear, _ = fit_ols(df, "happiness_score", ["gdp_per_capita_ppp"])
    model_log, _ = fit_ols(df, "happiness_score", ["log_gdp_per_capita"])
    model_multi, _ = fit_ols(df, "happiness_score", available_multi_vars)
    std_df = df[["happiness_score", *available_multi_vars]].dropna().copy()
    std_df["happiness_score"] = zscore(std_df["happiness_score"])
    for column in available_multi_vars:
        std_df[column] = zscore(std_df[column])
    model_standardized, _ = fit_ols(std_df, "happiness_score", available_multi_vars)

    regression_rows.extend(summarize_model("linear_gdp", model_linear))
    regression_rows.extend(summarize_model("log_gdp", model_log))
    regression_rows.extend(summarize_model("multivariate", model_multi))
    regression_rows.extend(summarize_model("multivariate_standardized", model_standardized))
    return pd.DataFrame(regression_rows)


def factor_correlations(df: pd.DataFrame) -> pd.DataFrame:
    factor_rows = []
    factor_columns = [
        ("Income (GDP PPP)", "gdp_per_capita_ppp"),
        ("Log income", "log_gdp_per_capita"),
        ("Social support contribution", "whr_social_support_contribution"),
        ("Healthy life contribution", "whr_healthy_life_contribution"),
        ("Freedom contribution", "whr_freedom_contribution"),
        ("Corruption contribution", "whr_corruption_contribution"),
        ("Generosity contribution", "whr_generosity_contribution"),
        ("Unemployment", "wb_unemployment_rate"),
        ("Life expectancy", "wb_life_expectancy"),
        ("Inflation", "wb_inflation"),
        ("Gini", "owid_gini"),
    ]
    for label, column in factor_columns:
        sample = df[["happiness_score", column]].dropna()
        if len(sample) < 20:
            continue
        metrics = corr_metrics(sample[column], sample["happiness_score"])
        factor_rows.append({"factor": label, "column": column, "sample_n": len(sample), **metrics})
    return pd.DataFrame(factor_rows).sort_values("spearman_r", ascending=False)


def run_alternative_models(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    model_specs = [
        ("Model 1", ["log_gdp_per_capita"], "Income only (log GDP)"),
        ("Model 2", ["whr_social_support_contribution"], "Social support only"),
        ("Model 3", ["whr_healthy_life_contribution"], "Health only"),
        ("Model 4", ["whr_freedom_contribution"], "Freedom only"),
        ("Model 5", ["log_gdp_per_capita", "whr_social_support_contribution"], "Income + support"),
        ("Model 6", ["log_gdp_per_capita", "whr_social_support_contribution", "whr_healthy_life_contribution"], "Income + support + health"),
        ("Model 7", ["log_gdp_per_capita", "whr_social_support_contribution", "whr_healthy_life_contribution", "whr_freedom_contribution"], "Income + support + health + freedom"),
    ]
    summary_rows = []
    coef_tables = []
    for name, predictors, label in model_specs:
        model, sample = fit_ols(df, "happiness_score", predictors)
        summary_rows.append(
            {
                "model": name,
                "label": label,
                "predictors": ", ".join(predictors),
                "sample_n": len(sample),
                "adj_r_squared": float(model.rsquared_adj),
                "aic": float(model.aic),
                "bic": float(model.bic),
                "income_coef": float(model.params.get("log_gdp_per_capita", np.nan)),
                "income_p_value": float(model.pvalues.get("log_gdp_per_capita", np.nan)),
            }
        )
        coef_df, _ = standardized_model_summary(df, "happiness_score", predictors, name)
        coef_tables.append(coef_df)
    return pd.DataFrame(summary_rows), pd.concat(coef_tables, ignore_index=True)


def run_shape_models(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    sample = df[["country", "gdp_per_capita_ppp", "log_gdp_per_capita", "happiness_score"]].dropna().copy()
    results = []

    linear_model, _ = fit_ols(sample, "happiness_score", ["gdp_per_capita_ppp"])
    sample["pred_linear"] = linear_model.predict(sm.add_constant(sample[["gdp_per_capita_ppp"]], has_constant="add"))
    results.append({"model": "Linear GDP", "adj_r_squared": float(linear_model.rsquared_adj), "aic": float(linear_model.aic), "bic": float(linear_model.bic), "rmse": float(np.sqrt(np.mean((sample["happiness_score"] - sample["pred_linear"]) ** 2)))})

    log_model, _ = fit_ols(sample, "happiness_score", ["log_gdp_per_capita"])
    sample["pred_log_gdp"] = log_model.predict(sm.add_constant(sample[["log_gdp_per_capita"]], has_constant="add"))
    results.append({"model": "Log GDP", "adj_r_squared": float(log_model.rsquared_adj), "aic": float(log_model.aic), "bic": float(log_model.bic), "rmse": float(np.sqrt(np.mean((sample["happiness_score"] - sample["pred_log_gdp"]) ** 2)))})

    quad = sample.copy()
    quad["log_gdp_sq"] = quad["log_gdp_per_capita"] ** 2
    quad_model, _ = fit_ols(quad, "happiness_score", ["log_gdp_per_capita", "log_gdp_sq"])
    quad_pred = quad_model.predict(sm.add_constant(quad[["log_gdp_per_capita", "log_gdp_sq"]], has_constant="add"))
    results.append({"model": "Quadratic log GDP", "adj_r_squared": float(quad_model.rsquared_adj), "aic": float(quad_model.aic), "bic": float(quad_model.bic), "rmse": float(np.sqrt(np.mean((quad["happiness_score"] - quad_pred) ** 2)))})

    cubic = sample.copy()
    cubic["log_gdp_sq"] = cubic["log_gdp_per_capita"] ** 2
    cubic["log_gdp_cu"] = cubic["log_gdp_per_capita"] ** 3
    cubic_model, _ = fit_ols(cubic, "happiness_score", ["log_gdp_per_capita", "log_gdp_sq", "log_gdp_cu"])
    cubic_pred = cubic_model.predict(sm.add_constant(cubic[["log_gdp_per_capita", "log_gdp_sq", "log_gdp_cu"]], has_constant="add"))
    results.append({"model": "Polynomial degree 3", "adj_r_squared": float(cubic_model.rsquared_adj), "aic": float(cubic_model.aic), "bic": float(cubic_model.bic), "rmse": float(np.sqrt(np.mean((cubic["happiness_score"] - cubic_pred) ** 2)))})

    spline_basis = patsy.dmatrix("bs(log_gdp_per_capita, df=4, include_intercept=False)", sample, return_type="dataframe")
    spline_design = sm.add_constant(spline_basis, has_constant="add")
    spline_model = fit_design(sample, "happiness_score", spline_design)
    spline_pred = spline_model.predict(spline_design)
    results.append({"model": "Spline df=4", "adj_r_squared": float(spline_model.rsquared_adj), "aic": float(spline_model.aic), "bic": float(spline_model.bic), "rmse": float(np.sqrt(np.mean((sample["happiness_score"] - spline_pred) ** 2)))})

    lowess = sm.nonparametric.lowess(sample["happiness_score"], sample["log_gdp_per_capita"], frac=0.3, return_sorted=False)
    lowess_r2 = 1 - (np.sum((sample["happiness_score"] - lowess) ** 2) / np.sum((sample["happiness_score"] - sample["happiness_score"].mean()) ** 2))
    results.append({"model": "LOWESS", "adj_r_squared": float(lowess_r2), "aic": np.nan, "bic": np.nan, "rmse": float(np.sqrt(np.mean((sample["happiness_score"] - lowess) ** 2)))})

    predictions = sample[["country", "gdp_per_capita_ppp", "log_gdp_per_capita", "happiness_score"]].copy()
    predictions["pred_linear_gdp"] = sample["pred_linear"]
    predictions["pred_log_gdp"] = sample["pred_log_gdp"]
    predictions["pred_lowess"] = lowess
    predictions["pred_quadratic"] = quad_pred.values
    predictions["pred_poly3"] = cubic_pred.values
    predictions["pred_spline"] = spline_pred.values
    return pd.DataFrame(results).sort_values(["adj_r_squared", "rmse"], ascending=[False, True]), predictions


def scan_threshold(df: pd.DataFrame) -> tuple[float | None, pd.DataFrame, pd.DataFrame]:
    sample = df[["country", "happiness_score", "log_gdp_per_capita", "gdp_per_capita_ppp"]].dropna().copy()
    if len(sample) < 40:
        return None, pd.DataFrame(), pd.DataFrame()
    base_model, _ = fit_ols(sample, "happiness_score", ["log_gdp_per_capita"])
    candidates = sample["log_gdp_per_capita"].quantile(np.linspace(0.2, 0.8, 25)).drop_duplicates()
    rows = []
    best_threshold = None
    best_aic = math.inf
    best_predictions = pd.DataFrame()
    for threshold in candidates:
        current = sample.copy()
        current["hinge"] = np.maximum(current["log_gdp_per_capita"] - threshold, 0.0)
        model, _ = fit_ols(current, "happiness_score", ["log_gdp_per_capita", "hinge"])
        current["pred_piecewise"] = model.predict(sm.add_constant(current[["log_gdp_per_capita", "hinge"]], has_constant="add"))
        current["residual_piecewise"] = current["happiness_score"] - current["pred_piecewise"]
        rows.append(
            {
                "threshold_log_income": float(threshold),
                "threshold_income": float(math.exp(threshold)),
                "aic": float(model.aic),
                "bic": float(model.bic),
                "adj_r_squared": float(model.rsquared_adj),
                "aic_improvement_vs_log": float(base_model.aic - model.aic),
                "base_slope": float(model.params["log_gdp_per_capita"]),
                "post_threshold_delta": float(model.params["hinge"]),
                "post_threshold_slope": float(model.params["log_gdp_per_capita"] + model.params["hinge"]),
            }
        )
        if model.aic < best_aic:
            best_aic = float(model.aic)
            best_threshold = float(threshold)
            best_predictions = current.copy()
    return best_threshold, pd.DataFrame(rows).sort_values("aic"), best_predictions


def build_residual_story_table(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    cols = [
        "country", "code", "year", "world_region", "happiness_score", "gdp_per_capita_ppp", "log_gdp_per_capita",
        "whr_social_support_contribution", "whr_healthy_life_contribution", "whr_freedom_contribution",
        "whr_corruption_contribution", "wb_unemployment_rate", "owid_gini",
    ]
    sample = df[cols].dropna(subset=["happiness_score", "log_gdp_per_capita"]).copy()
    model, _ = fit_ols(sample, "happiness_score", ["log_gdp_per_capita"])
    design = sm.add_constant(sample[["log_gdp_per_capita"]], has_constant="add")
    sample["expected_happiness"] = model.predict(design)
    sample["residual"] = sample["happiness_score"] - sample["expected_happiness"]
    sample["abs_residual"] = sample["residual"].abs()
    sample["income_percentile"] = sample["gdp_per_capita_ppp"].rank(pct=True, method="average")
    sample["high_income_top25"] = sample["income_percentile"] >= 0.75
    sample["lower_middle_half"] = sample["income_percentile"] <= 0.50
    for col in ["whr_social_support_contribution", "whr_healthy_life_contribution", "whr_freedom_contribution", "whr_corruption_contribution", "wb_unemployment_rate", "owid_gini"]:
        sample[f"{col}_median_gap"] = sample[col] - sample[col].median(skipna=True)
    sample = sample.sort_values("residual", ascending=False).reset_index(drop=True)
    model_df = pd.DataFrame({"intercept": [float(model.params["const"])], "slope_log_gdp": [float(model.params["log_gdp_per_capita"])], "sample_n": [int(model.sample_n)]})  # type: ignore[attr-defined]
    return sample, model_df


def top_outliers(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    full, _ = build_residual_story_table(df)
    top_positive = full.head(20).copy()
    top_negative = full.tail(20).sort_values("residual").copy()
    return full.sort_values("abs_residual", ascending=False).reset_index(drop=True), pd.concat([top_positive.assign(direction="positive"), top_negative.assign(direction="negative")], ignore_index=True)


def continent_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for region, group in df.groupby("world_region", dropna=True):
        sample = group[["happiness_score", "log_gdp_per_capita"]].dropna()
        if len(sample) < 8:
            continue
        model, _ = fit_ols(group, "happiness_score", ["log_gdp_per_capita"])
        metrics = corr_metrics(sample["log_gdp_per_capita"], sample["happiness_score"])
        rows.append({"world_region": region, "sample_n": len(sample), "pearson_log_gdp": metrics["pearson_r"], "spearman_log_gdp": metrics["spearman_r"], "log_slope": float(model.params["log_gdp_per_capita"]), "log_r_squared": float(model.rsquared)})
    return pd.DataFrame(rows).sort_values("log_r_squared", ascending=False)


def summarize_scenario(name: str, df: pd.DataFrame, note: str) -> dict[str, Any]:
    sample = df[["country", "happiness_score", "gdp_per_capita_ppp", "log_gdp_per_capita"]].dropna().copy()
    result: dict[str, Any] = {"scenario": name, "sample_n": int(len(sample)), "note": note}
    if len(sample) < 8:
        result.update({"pearson_gdp": np.nan, "spearman_gdp": np.nan, "pearson_log_gdp": np.nan, "spearman_log_gdp": np.nan, "linear_r_squared": np.nan, "log_r_squared": np.nan, "linear_slope": np.nan, "log_slope": np.nan})
        return result
    gdp_corr = corr_metrics(sample["gdp_per_capita_ppp"], sample["happiness_score"])
    log_corr = corr_metrics(sample["log_gdp_per_capita"], sample["happiness_score"])
    linear_model, _ = fit_ols(sample, "happiness_score", ["gdp_per_capita_ppp"])
    log_model, _ = fit_ols(sample, "happiness_score", ["log_gdp_per_capita"])
    result.update({"pearson_gdp": gdp_corr["pearson_r"], "spearman_gdp": gdp_corr["spearman_r"], "pearson_log_gdp": log_corr["pearson_r"], "spearman_log_gdp": log_corr["spearman_r"], "linear_r_squared": float(linear_model.rsquared), "log_r_squared": float(log_model.rsquared), "linear_slope": float(linear_model.params["gdp_per_capita_ppp"]), "log_slope": float(log_model.params["log_gdp_per_capita"])})
    return result


def run_robustness_checks(df: pd.DataFrame) -> pd.DataFrame:
    rows = [summarize_scenario("baseline", df, "Main analysis sample")]
    excluded = {"Luxembourg", "Qatar", "Singapore", "United Arab Emirates", "Norway"}
    q10 = df["gdp_per_capita_ppp"].quantile(0.10)
    q90 = df["gdp_per_capita_ppp"].quantile(0.90)
    rows.append(summarize_scenario("exclude_rich_outliers", df[~df["country"].isin(excluded)], "Removed Luxembourg, Qatar, Singapore, UAE, Norway"))
    rows.append(summarize_scenario("drop_poorest_10pct", df[df["gdp_per_capita_ppp"] > q10], "Dropped poorest 10%"))
    rows.append(summarize_scenario("drop_richest_10pct", df[df["gdp_per_capita_ppp"] < q90], "Dropped richest 10%"))
    rows.append(summarize_scenario("oecd_only", df[df["code"].isin(OECD_CODES)], "OECD only"))
    rows.append(summarize_scenario("europe_only", df[df["world_region"] == "Europe"], "Europe only"))
    rows.append(summarize_scenario("asia_only", df[df["world_region"] == "Asia"], "Asia only"))
    rows.append(summarize_scenario("america_only", df[df["world_region"].isin(AMERICA_REGIONS)], "North and South America only"))
    rows.append(summarize_scenario("africa_only", df[df["world_region"] == "Africa"], "Africa only"))
    robustness = pd.DataFrame(rows)
    baseline = robustness.loc[robustness["scenario"] == "baseline"].iloc[0]
    for metric in ["pearson_log_gdp", "spearman_log_gdp", "log_r_squared"]:
        robustness[f"{metric}_delta_vs_baseline"] = robustness[metric] - baseline[metric]
    return robustness


def build_country_contrasts(df: pd.DataFrame) -> pd.DataFrame:
    cols = ["country", "code", "world_region", "gdp_per_capita_ppp", "log_gdp_per_capita", "happiness_score", "whr_social_support_contribution", "whr_healthy_life_contribution", "whr_freedom_contribution"]
    data = df[cols].dropna(subset=["gdp_per_capita_ppp", "log_gdp_per_capita", "happiness_score"]).copy()
    rows = []
    for region, region_df in data.groupby("world_region", dropna=True):
        items = region_df.to_dict("records")
        for left, right in combinations(items, 2):
            log_gap = abs(left["log_gdp_per_capita"] - right["log_gdp_per_capita"])
            happiness_gap = abs(left["happiness_score"] - right["happiness_score"])
            if log_gap <= 0.35 and happiness_gap >= 1.0:
                happier = left if left["happiness_score"] >= right["happiness_score"] else right
                less_happy = right if happier is left else left
                rows.append({"category": "similar_income_different_happiness", "score": happiness_gap - log_gap, "world_region": region, "country_a": happier["country"], "country_b": less_happy["country"], "gdp_a": happier["gdp_per_capita_ppp"], "gdp_b": less_happy["gdp_per_capita_ppp"], "happiness_a": happier["happiness_score"], "happiness_b": less_happy["happiness_score"], "social_support_a": happier["whr_social_support_contribution"], "social_support_b": less_happy["whr_social_support_contribution"], "health_a": happier["whr_healthy_life_contribution"], "health_b": less_happy["whr_healthy_life_contribution"], "freedom_a": happier["whr_freedom_contribution"], "freedom_b": less_happy["whr_freedom_contribution"]})
            if happiness_gap <= 0.35 and log_gap >= 0.70:
                poorer = left if left["gdp_per_capita_ppp"] <= right["gdp_per_capita_ppp"] else right
                richer = right if poorer is left else left
                rows.append({"category": "similar_happiness_different_income", "score": log_gap - happiness_gap, "world_region": region, "country_a": poorer["country"], "country_b": richer["country"], "gdp_a": poorer["gdp_per_capita_ppp"], "gdp_b": richer["gdp_per_capita_ppp"], "happiness_a": poorer["happiness_score"], "happiness_b": richer["happiness_score"], "social_support_a": poorer["whr_social_support_contribution"], "social_support_b": richer["whr_social_support_contribution"], "health_a": poorer["whr_healthy_life_contribution"], "health_b": richer["whr_healthy_life_contribution"], "freedom_a": poorer["whr_freedom_contribution"], "freedom_b": richer["whr_freedom_contribution"]})
            poorer = left if left["gdp_per_capita_ppp"] <= right["gdp_per_capita_ppp"] else right
            richer = right if poorer is left else left
            if log_gap >= 0.25 and poorer["happiness_score"] - richer["happiness_score"] >= 0.40:
                rows.append({"category": "poorer_but_happier_same_region", "score": (poorer["happiness_score"] - richer["happiness_score"]) + log_gap, "world_region": region, "country_a": poorer["country"], "country_b": richer["country"], "gdp_a": poorer["gdp_per_capita_ppp"], "gdp_b": richer["gdp_per_capita_ppp"], "happiness_a": poorer["happiness_score"], "happiness_b": richer["happiness_score"], "social_support_a": poorer["whr_social_support_contribution"], "social_support_b": richer["whr_social_support_contribution"], "health_a": poorer["whr_healthy_life_contribution"], "health_b": richer["whr_healthy_life_contribution"], "freedom_a": poorer["whr_freedom_contribution"], "freedom_b": richer["whr_freedom_contribution"]})
    contrast_df = pd.DataFrame(rows).sort_values("score", ascending=False).reset_index(drop=True)
    if contrast_df.empty:
        return contrast_df
    selected = []
    seen_pairs: set[tuple[str, str]] = set()
    for category, limit in [("similar_income_different_happiness", 6), ("similar_happiness_different_income", 4), ("poorer_but_happier_same_region", 5)]:
        subset = contrast_df[contrast_df["category"] == category]
        count = 0
        for row in subset.itertuples(index=False):
            pair = tuple(sorted((row.country_a, row.country_b)))
            if pair in seen_pairs:
                continue
            selected.append(row._asdict())
            seen_pairs.add(pair)
            count += 1
            if count >= limit:
                break
    return pd.DataFrame(selected)


def build_change_table(panel: pd.DataFrame) -> pd.DataFrame:
    cols = ["country", "code", "world_region", "year", "gdp_per_capita_ppp", "log_gdp_per_capita", "happiness_score", "whr_social_support_contribution", "whr_healthy_life_contribution", "whr_freedom_contribution"]
    data = panel[cols].dropna(subset=["gdp_per_capita_ppp", "log_gdp_per_capita", "happiness_score"]).copy()
    records = []
    for code, group in data.groupby("code", dropna=True):
        group = group.sort_values("year")
        years = set(group["year"].tolist())
        for span in [5, 10]:
            for current_year in sorted(years):
                prior_year = current_year - span
                if prior_year not in years:
                    continue
                current = group[group["year"] == current_year].iloc[-1]
                prior = group[group["year"] == prior_year].iloc[-1]
                records.append(
                    {
                        "code": code, "country": current["country"], "world_region": current["world_region"],
                        "start_year": int(prior_year), "end_year": int(current_year), "period_years": span,
                        "start_gdp_per_capita_ppp": float(prior["gdp_per_capita_ppp"]), "end_gdp_per_capita_ppp": float(current["gdp_per_capita_ppp"]),
                        "delta_gdp_per_capita_ppp": float(current["gdp_per_capita_ppp"] - prior["gdp_per_capita_ppp"]),
                        "delta_log_gdp": float(current["log_gdp_per_capita"] - prior["log_gdp_per_capita"]),
                        "delta_happiness": float(current["happiness_score"] - prior["happiness_score"]),
                        "delta_social_support": float(current["whr_social_support_contribution"] - prior["whr_social_support_contribution"]) if pd.notna(current["whr_social_support_contribution"]) and pd.notna(prior["whr_social_support_contribution"]) else np.nan,
                        "delta_health": float(current["whr_healthy_life_contribution"] - prior["whr_healthy_life_contribution"]) if pd.notna(current["whr_healthy_life_contribution"]) and pd.notna(prior["whr_healthy_life_contribution"]) else np.nan,
                        "delta_freedom": float(current["whr_freedom_contribution"] - prior["whr_freedom_contribution"]) if pd.notna(current["whr_freedom_contribution"]) and pd.notna(prior["whr_freedom_contribution"]) else np.nan,
                    }
                )
    change_df = pd.DataFrame(records)
    if change_df.empty:
        return change_df
    return change_df.sort_values(["period_years", "end_year"], ascending=[True, False]).drop_duplicates("code", keep="first").reset_index(drop=True)


def classify_change_stories(change_df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    if change_df.empty:
        return {name: pd.DataFrame() for name in ["income_up_happiness_up", "income_up_happiness_flat", "income_up_happiness_down", "happiness_up_without_income_boom"]}
    income_strong = change_df["delta_log_gdp"].quantile(0.75)
    happiness_strong = change_df["delta_happiness"].quantile(0.75)
    low_income_growth = change_df["delta_log_gdp"].quantile(0.40)
    return {
        "income_up_happiness_up": change_df[(change_df["delta_log_gdp"] >= income_strong) & (change_df["delta_happiness"] >= happiness_strong)].sort_values("delta_happiness", ascending=False),
        "income_up_happiness_flat": change_df[(change_df["delta_log_gdp"] >= income_strong) & (change_df["delta_happiness"].between(-0.20, 0.20))].sort_values("delta_log_gdp", ascending=False),
        "income_up_happiness_down": change_df[(change_df["delta_log_gdp"] >= income_strong) & (change_df["delta_happiness"] < 0)].sort_values("delta_happiness"),
        "happiness_up_without_income_boom": change_df[(change_df["delta_log_gdp"] <= low_income_growth) & (change_df["delta_happiness"] >= happiness_strong)].sort_values("delta_happiness", ascending=False),
    }


def run_analysis_bundle(df: pd.DataFrame, bundle_name: str) -> dict[str, Any]:
    base_sample = df[["country", "code", "year", "happiness_score", "gdp_per_capita_ppp", "log_gdp_per_capita"]].dropna()
    base_gdp_corr = corr_metrics(base_sample["gdp_per_capita_ppp"], base_sample["happiness_score"])
    base_log_corr = corr_metrics(base_sample["log_gdp_per_capita"], base_sample["happiness_score"])
    regression_df = regression_inventory(df)
    factor_df = factor_correlations(df)
    robustness_df = run_robustness_checks(df)
    alt_models_df, alt_coefs_df = run_alternative_models(df)
    shape_models_df, shape_predictions_df = run_shape_models(df)
    threshold_log, threshold_scan_df, piecewise_predictions_df = scan_threshold(df)
    threshold_income = float(math.exp(threshold_log)) if threshold_log is not None else None
    residual_story_df, residual_model_df = build_residual_story_table(df)
    outlier_full_df, outlier_top_df = top_outliers(df)
    continent_df = continent_summary(df)
    contrasts_df = build_country_contrasts(df)
    rich_but_less_happy_df = residual_story_df[(residual_story_df["high_income_top25"]) & (residual_story_df["residual"] < 0)].sort_values("residual")
    poorer_but_happier_df = residual_story_df[(residual_story_df["lower_middle_half"]) & (residual_story_df["residual"] > 0)].sort_values("residual", ascending=False)
    threshold_note = "No clear threshold candidate."
    if not threshold_scan_df.empty:
        best_row = threshold_scan_df.iloc[0]
        if best_row["aic_improvement_vs_log"] < 2:
            threshold_note = "Piecewise model does not improve meaningfully over the simple log model."
        elif abs(best_row["post_threshold_slope"]) < 0.05:
            threshold_note = "Best piecewise model suggests a near-flat slope after the breakpoint."
        else:
            threshold_note = "Best piecewise model still keeps a non-trivial positive slope after the breakpoint."
    return {
        "name": bundle_name,
        "sample_n": int(len(base_sample)),
        "base_gdp_corr": base_gdp_corr,
        "base_log_corr": base_log_corr,
        "regression_df": regression_df,
        "factor_df": factor_df,
        "robustness_df": robustness_df,
        "alt_models_df": alt_models_df,
        "alt_coefs_df": alt_coefs_df,
        "shape_models_df": shape_models_df,
        "shape_predictions_df": shape_predictions_df,
        "threshold_scan_df": threshold_scan_df,
        "piecewise_predictions_df": piecewise_predictions_df if not piecewise_predictions_df.empty else pd.DataFrame(columns=["country", "happiness_score", "log_gdp_per_capita", "gdp_per_capita_ppp", "hinge", "pred_piecewise", "residual_piecewise"]),
        "threshold_income": threshold_income,
        "threshold_log": threshold_log,
        "threshold_note": threshold_note,
        "residual_story_df": residual_story_df,
        "residual_model_df": residual_model_df,
        "outlier_full_df": outlier_full_df,
        "outlier_top_df": outlier_top_df,
        "continent_df": continent_df,
        "contrasts_df": contrasts_df,
        "rich_but_less_happy_df": rich_but_less_happy_df,
        "poorer_but_happier_df": poorer_but_happier_df,
        "top_outliers_positive": residual_story_df.sort_values("residual", ascending=False).head(5)["country"].tolist(),
        "top_outliers_negative": residual_story_df.sort_values("residual").head(5)["country"].tolist(),
        "top_contrasts": contrasts_df.head(5)[["country_a", "country_b"]].apply(lambda row: f"{row['country_a']} vs {row['country_b']}", axis=1).tolist() if not contrasts_df.empty else [],
    }


def save_bundle(bundle: dict[str, Any], prefix: str) -> None:
    bundle["factor_df"].to_csv(REPORTS_DIR / f"{prefix}correlation_table.csv", index=False)
    bundle["regression_df"].to_csv(REPORTS_DIR / f"{prefix}regression_results.csv", index=False)
    bundle["robustness_df"].to_csv(REPORTS_DIR / f"{prefix}robustness_checks.csv", index=False)
    bundle["alt_models_df"].to_csv(REPORTS_DIR / f"{prefix}alternative_models_summary.csv", index=False)
    bundle["alt_coefs_df"].to_csv(REPORTS_DIR / f"{prefix}alternative_models_standardized_coefficients.csv", index=False)
    bundle["shape_models_df"].to_csv(REPORTS_DIR / f"{prefix}model_shape_comparison.csv", index=False)
    bundle["shape_predictions_df"].to_csv(REPORTS_DIR / f"{prefix}model_shape_predictions.csv", index=False)
    bundle["threshold_scan_df"].to_csv(REPORTS_DIR / f"{prefix}threshold_scan.csv", index=False)
    bundle["piecewise_predictions_df"].to_csv(REPORTS_DIR / f"{prefix}piecewise_predictions.csv", index=False)
    bundle["outlier_full_df"].to_csv(REPORTS_DIR / f"{prefix}outliers_full.csv", index=False)
    bundle["outlier_top_df"].to_csv(REPORTS_DIR / f"{prefix}outliers_top20.csv", index=False)
    bundle["continent_df"].to_csv(REPORTS_DIR / f"{prefix}continents_summary.csv", index=False)
    bundle["residual_story_df"].to_csv(REPORTS_DIR / f"{prefix}country_residuals.csv", index=False)
    bundle["residual_model_df"].to_csv(REPORTS_DIR / f"{prefix}residual_model_summary.csv", index=False)
    bundle["rich_but_less_happy_df"].to_csv(REPORTS_DIR / f"{prefix}rich_but_less_happy.csv", index=False)
    bundle["poorer_but_happier_df"].to_csv(REPORTS_DIR / f"{prefix}poorer_but_happier.csv", index=False)
    bundle["contrasts_df"].to_csv(REPORTS_DIR / f"{prefix}country_contrasts.csv", index=False)


def main() -> None:
    ensure_project_dirs()
    panel = pd.read_csv(PROCESSED_DIR / "country_panel.csv")
    latest = pd.read_csv(PROCESSED_DIR / "country_latest.csv")
    single_year = pd.read_csv(PROCESSED_DIR / "country_single_year.csv")
    prepare_summary = json.loads((REPORTS_DIR / "prepare_data_summary.json").read_text(encoding="utf-8"))
    main_year = int(prepare_summary["single_year_main_year"])

    change_df = build_change_table(panel)
    change_groups = classify_change_stories(change_df)
    change_df.to_csv(REPORTS_DIR / "country_change_over_time.csv", index=False)
    for name, group_df in change_groups.items():
        group_df.to_csv(REPORTS_DIR / f"{name}.csv", index=False)

    main_bundle = run_analysis_bundle(single_year, "single_year_main")
    latest_bundle = run_analysis_bundle(latest, "latest_exploratory")

    save_bundle(main_bundle, "")
    save_bundle(latest_bundle, "latest_exploratory_")

    variant_rows = []
    for year in [main_year, 2023, 2022]:
        year_df = panel[(panel["year"] == year) & panel["happiness_score"].notna() & panel["gdp_per_capita_ppp"].notna()].copy()
        if year_df.empty:
            continue
        bundle = run_analysis_bundle(year_df, f"year_{year}")
        variant_rows.append(
            {
                "dataset": f"single_year_{year}",
                "year": year,
                "sample_n": bundle["sample_n"],
                "pearson_log_gdp": bundle["base_log_corr"]["pearson_r"],
                "spearman_log_gdp": bundle["base_log_corr"]["spearman_r"],
                "linear_r_squared": float(bundle["regression_df"].query("model == 'linear_gdp'")["r_squared"].iloc[0]),
                "log_r_squared": float(bundle["regression_df"].query("model == 'log_gdp'")["r_squared"].iloc[0]),
                "threshold_note": bundle["threshold_note"],
                "top_positive_outlier": ", ".join(bundle["top_outliers_positive"][:3]),
                "top_negative_outlier": ", ".join(bundle["top_outliers_negative"][:3]),
            }
        )

    latest_log_r2 = float(latest_bundle["regression_df"].query("model == 'log_gdp'")["r_squared"].iloc[0])
    main_log_r2 = float(main_bundle["regression_df"].query("model == 'log_gdp'")["r_squared"].iloc[0])
    comparison_df = pd.DataFrame(
        [
            {
                "dataset": "latest_exploratory",
                "main_year_or_rule": "latest available by country",
                "sample_n": latest_bundle["sample_n"],
                "pearson_log_gdp": latest_bundle["base_log_corr"]["pearson_r"],
                "spearman_log_gdp": latest_bundle["base_log_corr"]["spearman_r"],
                "linear_r_squared": float(latest_bundle["regression_df"].query("model == 'linear_gdp'")["r_squared"].iloc[0]),
                "log_r_squared": latest_log_r2,
                "top_outliers": " | ".join(latest_bundle["top_outliers_positive"][:2] + latest_bundle["top_outliers_negative"][:2]),
                "top_contrasts": " | ".join(latest_bundle["top_contrasts"][:3]),
                "main_conclusion": "Exploratory mixed-year view keeps the global positive link, but mixes years.",
            },
            {
                "dataset": "single_year_main",
                "main_year_or_rule": str(main_year),
                "sample_n": main_bundle["sample_n"],
                "pearson_log_gdp": main_bundle["base_log_corr"]["pearson_r"],
                "spearman_log_gdp": main_bundle["base_log_corr"]["spearman_r"],
                "linear_r_squared": float(main_bundle["regression_df"].query("model == 'linear_gdp'")["r_squared"].iloc[0]),
                "log_r_squared": main_log_r2,
                "top_outliers": " | ".join(main_bundle["top_outliers_positive"][:2] + main_bundle["top_outliers_negative"][:2]),
                "top_contrasts": " | ".join(main_bundle["top_contrasts"][:3]),
                "main_conclusion": "Strict same-year view becomes the main evidence base.",
            },
        ]
    )
    comparison_df.to_csv(REPORTS_DIR / "latest_vs_single_year_metrics.csv", index=False)
    pd.DataFrame(variant_rows).to_csv(REPORTS_DIR / "single_year_variants_comparison.csv", index=False)

    dropped = pd.read_csv(REPORTS_DIR / "single_year_dropped_countries.csv")
    if not dropped.empty:
        dropped_reason_summary = dropped.groupby("reason", as_index=False).size().rename(columns={"size": "countries"})
    else:
        dropped_reason_summary = pd.DataFrame(columns=["reason", "countries"])
    dropped_reason_summary.to_csv(REPORTS_DIR / "single_year_dropped_reason_summary.csv", index=False)

    save_json(
        REPORTS_DIR / "analysis_summary.json",
        {
            "main_analysis_type": "strict_single_year",
            "main_single_year": main_year,
            "sample_country_count": int(main_bundle["sample_n"]),
            "exploratory_latest_country_count": int(latest_bundle["sample_n"]),
            "pearson_log_gdp_happiness": {"r": main_bundle["base_log_corr"]["pearson_r"], "p": main_bundle["base_log_corr"]["pearson_p"]},
            "spearman_log_gdp_happiness": {"r": main_bundle["base_log_corr"]["spearman_r"], "p": main_bundle["base_log_corr"]["spearman_p"]},
            "exploratory_latest_pearson_log_gdp_happiness": {"r": latest_bundle["base_log_corr"]["pearson_r"], "p": latest_bundle["base_log_corr"]["pearson_p"]},
            "model_r_squared": {"single_year_linear_gdp": float(main_bundle["regression_df"].query("model == 'linear_gdp'")["r_squared"].iloc[0]), "single_year_log_gdp": main_log_r2, "latest_exploratory_log_gdp": latest_log_r2},
            "best_threshold_income": main_bundle["threshold_income"],
            "best_threshold_log_income": main_bundle["threshold_log"],
            "threshold_note": main_bundle["threshold_note"],
            "best_shape_model": main_bundle["shape_models_df"].iloc[0]["model"] if not main_bundle["shape_models_df"].empty else None,
            "best_alt_model": main_bundle["alt_models_df"].sort_values("adj_r_squared", ascending=False).iloc[0]["model"] if not main_bundle["alt_models_df"].empty else None,
            "country_residual_cards_count": int(len(main_bundle["residual_story_df"])),
            "country_contrasts_count": int(len(main_bundle["contrasts_df"])),
            "change_story_rows": int(len(change_df)),
            "latest_vs_single_year_log_r2_delta": float(main_log_r2 - latest_log_r2),
            "dropped_from_single_year_count": int(len(dropped)),
            "notes": [
                "Main conclusions should now rely on the strict single-year cross-section.",
                "latest_exploratory outputs are preserved with a latest_exploratory_ prefix.",
                "2023 and 2022 are included as sensitivity checks for the single-year choice.",
            ],
        },
    )

    print("Analysis complete.")
    print(f"Main single-year sample: {main_bundle['sample_n']} countries in {main_year}")
    print(f"Exploratory latest sample: {latest_bundle['sample_n']} countries")
    print(f"Single-year vs latest log R^2 delta: {main_log_r2 - latest_log_r2:+.3f}")


if __name__ == "__main__":
    main()
