from __future__ import annotations

import json

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from common import FIGURES_DIR, OECD_CODES, PROCESSED_DIR, REPORTS_DIR, ensure_project_dirs


def save_chart(fig: plt.Figure, data: pd.DataFrame, png_name: str, csv_name: str) -> None:
    fig.savefig(FIGURES_DIR / png_name, dpi=220, bbox_inches="tight")
    data.to_csv(FIGURES_DIR / csv_name, index=False)
    plt.close(fig)


def annotate_extremes(ax: plt.Axes, df: pd.DataFrame, x: str, y: str, label: str, limit: int = 10) -> None:
    for row in df.head(limit).itertuples(index=False):
        ax.annotate(getattr(row, label), (getattr(row, x), getattr(row, y)), xytext=(4, 4), textcoords="offset points", fontsize=9)


def main() -> None:
    ensure_project_dirs()
    sns.set_theme(style="whitegrid")
    plt.rcParams.update(
        {
            "figure.figsize": (12, 8),
            "axes.titlesize": 20,
            "axes.labelsize": 15,
            "xtick.labelsize": 12,
            "ytick.labelsize": 12,
            "legend.fontsize": 11,
        }
    )

    analysis = json.loads((REPORTS_DIR / "analysis_summary.json").read_text(encoding="utf-8"))
    main_year = int(analysis["main_single_year"])

    main_sample = pd.read_csv(PROCESSED_DIR / "country_single_year.csv")
    correlations = pd.read_csv(REPORTS_DIR / "correlation_table.csv")
    regressions = pd.read_csv(REPORTS_DIR / "regression_results.csv")
    threshold_scan = pd.read_csv(REPORTS_DIR / "threshold_scan.csv")
    model_predictions = pd.read_csv(REPORTS_DIR / "model_shape_predictions.csv")
    robustness = pd.read_csv(REPORTS_DIR / "robustness_checks.csv")
    continents = pd.read_csv(REPORTS_DIR / "continents_summary.csv")
    alt_models = pd.read_csv(REPORTS_DIR / "alternative_models_summary.csv")
    outliers_full = pd.read_csv(REPORTS_DIR / "outliers_full.csv")
    outliers_top = pd.read_csv(REPORTS_DIR / "outliers_top20.csv")
    piecewise_predictions = pd.read_csv(REPORTS_DIR / "piecewise_predictions.csv")
    residuals = pd.read_csv(REPORTS_DIR / "country_residuals.csv")
    rich_less = pd.read_csv(REPORTS_DIR / "rich_but_less_happy.csv")
    poorer_happier = pd.read_csv(REPORTS_DIR / "poorer_but_happier.csv")
    change_df = pd.read_csv(REPORTS_DIR / "country_change_over_time.csv")
    income_up_down = pd.read_csv(REPORTS_DIR / "income_up_happiness_down.csv")
    income_up_flat = pd.read_csv(REPORTS_DIR / "income_up_happiness_flat.csv")
    happiness_without_boom = pd.read_csv(REPORTS_DIR / "happiness_up_without_income_boom.csv")

    scatter_df = main_sample[["country", "year", "happiness_score", "gdp_per_capita_ppp"]].dropna().sort_values("gdp_per_capita_ppp")
    fig, ax = plt.subplots()
    sns.scatterplot(data=scatter_df, x="gdp_per_capita_ppp", y="happiness_score", s=75, color="#1f6aa5", alpha=0.8, ax=ax)
    ax.set_title(f"Happiness vs Income Across Countries ({main_year})")
    ax.set_xlabel("GDP per capita, PPP (constant 2021 international $)")
    ax.set_ylabel("Happiness / Life Ladder")
    save_chart(fig, scatter_df, "01_happiness_vs_income_country.png", "01_happiness_vs_income_country.csv")

    log_df = main_sample[["country", "year", "happiness_score", "log_gdp_per_capita"]].dropna().sort_values("log_gdp_per_capita")
    fig, ax = plt.subplots()
    sns.regplot(
        data=log_df,
        x="log_gdp_per_capita",
        y="happiness_score",
        scatter_kws={"s": 70, "alpha": 0.75, "color": "#0f766e"},
        line_kws={"color": "#b91c1c", "lw": 2.5},
        ax=ax,
    )
    ax.set_title(f"Log Income Fits Happiness Better ({main_year})")
    ax.set_xlabel("Log GDP per capita, PPP")
    ax.set_ylabel("Happiness / Life Ladder")
    save_chart(fig, log_df, "02_log_income_vs_happiness.png", "02_log_income_vs_happiness.csv")

    diminishing_df = model_predictions[["country", "gdp_per_capita_ppp", "happiness_score", "pred_lowess"]].dropna().sort_values("gdp_per_capita_ppp")
    fig, ax = plt.subplots()
    sns.scatterplot(data=diminishing_df, x="gdp_per_capita_ppp", y="happiness_score", s=45, alpha=0.35, color="#94a3b8", ax=ax)
    ax.plot(diminishing_df["gdp_per_capita_ppp"], diminishing_df["pred_lowess"], color="#ca8a04", linewidth=3)
    ax.set_xscale("log")
    ax.set_title(f"Income Rises, but the Happiness Gain Slows Down ({main_year})")
    ax.set_xlabel("GDP per capita, PPP (log scale)")
    ax.set_ylabel("Happiness / Life Ladder")
    save_chart(fig, diminishing_df, "03_diminishing_returns.png", "03_diminishing_returns.csv")

    groups_df = main_sample[["country", "happiness_score", "log_gdp_per_capita", "income_group"]].dropna()
    fig, ax = plt.subplots()
    sns.scatterplot(data=groups_df, x="log_gdp_per_capita", y="happiness_score", hue="income_group", s=65, alpha=0.75, ax=ax)
    sns.regplot(data=groups_df, x="log_gdp_per_capita", y="happiness_score", scatter=False, color="black", line_kws={"lw": 1.8, "alpha": 0.6}, ax=ax)
    ax.set_title(f"Rich vs Poor Country Groups ({main_year})")
    ax.set_xlabel("Log GDP per capita, PPP")
    ax.set_ylabel("Happiness / Life Ladder")
    save_chart(fig, groups_df, "04_country_groups_income_effect.png", "04_country_groups_income_effect.csv")

    factor_chart = correlations.copy()
    factor_chart["abs_spearman"] = factor_chart["spearman_r"].abs()
    factor_chart = factor_chart.sort_values("abs_spearman", ascending=True)
    fig, ax = plt.subplots()
    sns.barplot(data=factor_chart, x="spearman_r", y="factor", hue="factor", palette="crest", legend=False, ax=ax)
    ax.set_title(f"What Tracks Happiness Most Strongly? ({main_year})")
    ax.set_xlabel("Spearman correlation with happiness")
    ax.set_ylabel("")
    save_chart(fig, factor_chart, "05_factors_comparison.png", "05_factors_comparison.csv")

    if not threshold_scan.empty:
        best = threshold_scan.iloc[0]
        threshold_df = threshold_scan.sort_values("threshold_income")
        fig, ax = plt.subplots()
        ax.plot(threshold_df["threshold_income"], threshold_df["post_threshold_slope"], color="#7c3aed", linewidth=2.5)
        ax.axvline(best["threshold_income"], color="#dc2626", linestyle="--", linewidth=2)
        ax.set_xscale("log")
        ax.set_title(f"Exploratory Threshold Check ({main_year})")
        ax.set_xlabel("Candidate income threshold (GDP per capita, PPP)")
        ax.set_ylabel("Estimated slope after threshold")
        save_chart(fig, threshold_df, "06_income_threshold_check.png", "06_income_threshold_check.csv")

    standardized = regressions[regressions["model"] == "multivariate_standardized"].copy()
    standardized = standardized[standardized["variable"] != "const"].copy()
    standardized["abs_coefficient"] = standardized["coefficient"].abs()
    standardized = standardized.sort_values("abs_coefficient", ascending=True)
    fig, ax = plt.subplots()
    sns.barplot(data=standardized, x="coefficient", y="variable", hue="variable", palette="viridis", legend=False, ax=ax)
    ax.set_title(f"Key Takeaway: Income Matters, But Not Alone ({main_year})")
    ax.set_xlabel("Standardized association in multivariate model")
    ax.set_ylabel("")
    save_chart(fig, standardized, "07_key_takeaway_chart.png", "07_key_takeaway_chart.csv")

    order = [
        "baseline", "exclude_rich_outliers", "drop_poorest_10pct", "drop_richest_10pct",
        "oecd_only", "europe_only", "asia_only", "america_only", "africa_only",
    ]
    robustness_plot = robustness.copy()
    robustness_plot["scenario"] = pd.Categorical(robustness_plot["scenario"], categories=order, ordered=True)
    robustness_plot = robustness_plot.sort_values("scenario")
    fig, ax = plt.subplots(figsize=(14, 8))
    sns.barplot(data=robustness_plot, x="scenario", y="log_r_squared", color="#2563eb", ax=ax)
    baseline_r2 = float(robustness_plot.loc[robustness_plot["scenario"] == "baseline", "log_r_squared"].iloc[0])
    ax.axhline(baseline_r2, color="#dc2626", linestyle="--", linewidth=2)
    ax.set_title(f"How Much Does the Income-Happiness Link Survive Stress Tests? ({main_year})")
    ax.set_xlabel("")
    ax.set_ylabel("R^2 for log-income model")
    ax.tick_params(axis="x", rotation=45)
    save_chart(fig, robustness_plot, "robustness_before_after.png", "robustness_before_after.csv")

    fig, ax = plt.subplots()
    continents_plot = continents.sort_values("log_r_squared", ascending=True)
    sns.barplot(data=continents_plot, x="log_r_squared", y="world_region", hue="world_region", palette="mako", legend=False, ax=ax)
    ax.set_title(f"Income-Happiness Strength by Continent ({main_year})")
    ax.set_xlabel("R^2 for log-income model")
    ax.set_ylabel("")
    save_chart(fig, continents_plot, "continents_comparison.png", "continents_comparison.csv")

    oecd_world = main_sample.copy()
    oecd_world["group"] = oecd_world["code"].apply(lambda x: "OECD" if x in OECD_CODES else "Non-OECD world")
    oecd_world = oecd_world[["country", "group", "log_gdp_per_capita", "happiness_score"]].dropna()
    fig, ax = plt.subplots()
    sns.scatterplot(data=oecd_world, x="log_gdp_per_capita", y="happiness_score", hue="group", alpha=0.75, s=65, ax=ax)
    for group, color in [("OECD", "#b91c1c"), ("Non-OECD world", "#1d4ed8")]:
        subset = oecd_world[oecd_world["group"] == group]
        sns.regplot(data=subset, x="log_gdp_per_capita", y="happiness_score", scatter=False, color=color, line_kws={"lw": 2.5}, ax=ax)
    ax.set_title(f"OECD vs the Rest of the World ({main_year})")
    ax.set_xlabel("Log GDP per capita, PPP")
    ax.set_ylabel("Happiness / Life Ladder")
    save_chart(fig, oecd_world, "oecd_vs_world.png", "oecd_vs_world.csv")

    outlier_plot = outliers_full[["country", "world_region", "gdp_per_capita_ppp", "happiness_score", "expected_happiness", "residual"]].copy()
    highlight = pd.concat([outliers_top.head(8), outliers_top.tail(8)], ignore_index=True)
    fig, ax = plt.subplots(figsize=(13, 8))
    sns.scatterplot(data=outlier_plot, x="gdp_per_capita_ppp", y="residual", hue="world_region", s=65, alpha=0.7, ax=ax)
    ax.axhline(0, color="black", linewidth=1.2)
    ax.set_xscale("log")
    ax.set_title(f"Countries Far Above or Below the Income-Based Prediction ({main_year})")
    ax.set_xlabel("GDP per capita, PPP (log scale)")
    ax.set_ylabel("Actual happiness minus expected happiness")
    annotate_extremes(ax, highlight[["country", "gdp_per_capita_ppp", "residual"]], "gdp_per_capita_ppp", "residual", "country", limit=16)
    save_chart(fig, outlier_plot, "outliers.png", "outliers.csv")

    residual_plot = outliers_full[["country", "expected_happiness", "residual"]].copy()
    fig, ax = plt.subplots()
    sns.scatterplot(data=residual_plot, x="expected_happiness", y="residual", color="#0f766e", s=65, alpha=0.8, ax=ax)
    ax.axhline(0, color="black", linewidth=1.2)
    ax.set_title(f"Residuals of the Log-Income Model ({main_year})")
    ax.set_xlabel("Expected happiness from income model")
    ax.set_ylabel("Residual")
    save_chart(fig, residual_plot, "residuals.png", "residuals.csv")

    if not piecewise_predictions.empty:
        piecewise_plot = piecewise_predictions.sort_values("gdp_per_capita_ppp")
        fig, ax = plt.subplots()
        sns.scatterplot(data=piecewise_plot, x="gdp_per_capita_ppp", y="happiness_score", s=45, alpha=0.35, color="#94a3b8", ax=ax)
        ax.plot(piecewise_plot["gdp_per_capita_ppp"], piecewise_plot["pred_piecewise"], color="#7c3aed", linewidth=3, label="Piecewise fit")
        if "pred_log_gdp" in model_predictions.columns:
            ordered = model_predictions.sort_values("gdp_per_capita_ppp")
            ax.plot(ordered["gdp_per_capita_ppp"], ordered["pred_log_gdp"], color="#dc2626", linewidth=2, linestyle="--", label="Simple log fit")
        ax.set_xscale("log")
        ax.set_title(f"Piecewise Regression vs Simple Log Model ({main_year})")
        ax.set_xlabel("GDP per capita, PPP (log scale)")
        ax.set_ylabel("Happiness / Life Ladder")
        ax.legend()
        save_chart(fig, piecewise_plot, "piecewise_regression.png", "piecewise_regression.csv")

    alt_plot = alt_models.sort_values("adj_r_squared", ascending=True)
    fig, ax = plt.subplots()
    sns.barplot(data=alt_plot, x="adj_r_squared", y="label", hue="label", palette="rocket", legend=False, ax=ax)
    ax.set_title(f"Alternative Explanations: Which Models Fit Better? ({main_year})")
    ax.set_xlabel("Adjusted R^2")
    ax.set_ylabel("")
    save_chart(fig, alt_plot, "alternative_models.png", "alternative_models.csv")

    expected_actual = residuals[["country", "expected_happiness", "happiness_score", "residual", "gdp_per_capita_ppp"]].copy()
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.scatterplot(data=expected_actual, x="expected_happiness", y="happiness_score", hue="residual", palette="coolwarm", s=70, ax=ax)
    min_val = min(expected_actual["expected_happiness"].min(), expected_actual["happiness_score"].min())
    max_val = max(expected_actual["expected_happiness"].max(), expected_actual["happiness_score"].max())
    ax.plot([min_val, max_val], [min_val, max_val], color="black", linestyle="--", linewidth=1.5)
    ax.set_title(f"Expected vs Actual Happiness ({main_year})")
    ax.set_xlabel("Expected happiness from log-income model")
    ax.set_ylabel("Actual happiness")
    annotate_extremes(ax, residuals.sort_values("abs_residual", ascending=False)[["country", "expected_happiness", "happiness_score"]], "expected_happiness", "happiness_score", "country", limit=10)
    save_chart(fig, expected_actual, "expected_vs_actual_happiness.png", "expected_vs_actual_happiness.csv")

    pos_resid = residuals.sort_values("residual", ascending=False).head(15)
    fig, ax = plt.subplots(figsize=(11, 9))
    sns.barplot(data=pos_resid.sort_values("residual"), x="residual", y="country", hue="country", palette="Greens", legend=False, ax=ax)
    ax.set_title(f"Countries Happier Than Income Predicts ({main_year})")
    ax.set_xlabel("Residual: actual - expected happiness")
    ax.set_ylabel("")
    save_chart(fig, pos_resid, "happier_than_income_predicts.png", "happier_than_income_predicts.csv")

    neg_resid = residuals.sort_values("residual").head(15)
    fig, ax = plt.subplots(figsize=(11, 9))
    sns.barplot(data=neg_resid, x="residual", y="country", hue="country", palette="Reds_r", legend=False, ax=ax)
    ax.set_title(f"Countries Less Happy Than Income Predicts ({main_year})")
    ax.set_xlabel("Residual: actual - expected happiness")
    ax.set_ylabel("")
    save_chart(fig, neg_resid, "less_happy_than_income_predicts.png", "less_happy_than_income_predicts.csv")

    fig, ax = plt.subplots(figsize=(11, 8))
    rich_plot = rich_less.head(15).copy()
    sns.barplot(data=rich_plot.sort_values("residual"), x="residual", y="country", hue="world_region", dodge=False, palette="flare", ax=ax)
    ax.set_title(f"Rich But Less Happy Than the Model Predicts ({main_year})")
    ax.set_xlabel("Residual")
    ax.set_ylabel("")
    save_chart(fig, rich_plot, "rich_but_less_happy.png", "rich_but_less_happy.csv")

    fig, ax = plt.subplots(figsize=(11, 8))
    poor_plot = poorer_happier.head(15).copy()
    sns.barplot(data=poor_plot.sort_values("residual"), x="residual", y="country", hue="world_region", dodge=False, palette="crest", ax=ax)
    ax.set_title(f"Poorer But Happier Than the Model Predicts ({main_year})")
    ax.set_xlabel("Residual")
    ax.set_ylabel("")
    save_chart(fig, poor_plot, "poorer_but_happier.png", "poorer_but_happier.csv")

    fig, ax = plt.subplots(figsize=(13, 9))
    sns.scatterplot(data=change_df, x="delta_log_gdp", y="delta_happiness", hue="world_region", s=70, alpha=0.8, ax=ax)
    ax.axhline(0, color="black", linewidth=1.0)
    ax.axvline(0, color="black", linewidth=1.0)
    ax.set_title("Income Change vs Happiness Change")
    ax.set_xlabel("Change in log GDP per capita")
    ax.set_ylabel("Change in happiness")
    highlights = pd.concat([income_up_down.head(6), income_up_flat.head(4), happiness_without_boom.head(6)], ignore_index=True).drop_duplicates("country")
    annotate_extremes(ax, highlights[["country", "delta_log_gdp", "delta_happiness"]], "delta_log_gdp", "delta_happiness", "country", limit=12)
    save_chart(fig, change_df, "change_over_time_income_vs_happiness.png", "change_over_time_income_vs_happiness.csv")

    story_map = residuals[["country", "gdp_per_capita_ppp", "happiness_score", "expected_happiness", "residual"]].dropna().sort_values("gdp_per_capita_ppp")
    fig, ax = plt.subplots(figsize=(13, 9))
    sns.scatterplot(data=story_map, x="gdp_per_capita_ppp", y="happiness_score", color="#9ca3af", s=50, alpha=0.6, ax=ax)
    ax.plot(story_map["gdp_per_capita_ppp"], story_map["expected_happiness"], color="#111827", linewidth=2.5, label="Income model")
    highlight_story = pd.concat([residuals.sort_values("residual", ascending=False).head(5), residuals.sort_values("residual").head(5)], ignore_index=True)
    sns.scatterplot(data=highlight_story, x="gdp_per_capita_ppp", y="happiness_score", hue="country", s=120, ax=ax)
    annotate_extremes(ax, highlight_story[["country", "gdp_per_capita_ppp", "happiness_score"]], "gdp_per_capita_ppp", "happiness_score", "country", limit=10)
    ax.set_xscale("log")
    ax.set_title(f"Story Map: Income, Happiness, and the Outliers ({main_year})")
    ax.set_xlabel("GDP per capita, PPP (log scale)")
    ax.set_ylabel("Actual happiness")
    ax.legend(loc="best", fontsize=9)
    save_chart(fig, story_map, "story_map.png", "story_map.csv")

    print("Visualizations saved.")


if __name__ == "__main__":
    main()
