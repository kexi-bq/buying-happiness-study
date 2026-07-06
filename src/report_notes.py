from __future__ import annotations

import json

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from common import PROCESSED_DIR, REPORTS_DIR, ensure_project_dirs


PAPER_NOTES = [
    {
        "study": "Kahneman & Deaton (2010)",
        "what_measured": "More than 450,000 Gallup-Healthways responses in the United States. The paper separated life evaluation from day-to-day emotional wellbeing.",
        "takeaway": "Life evaluation kept rising with income, while emotional wellbeing improved mainly up to about $75,000 annual income.",
        "tension": "The famous 'happiness ceiling' came from one country, one period, and one measurement approach, so it should not be universalized too fast.",
        "source": "https://www.pnas.org/doi/10.1073/pnas.1011492107",
    },
    {
        "study": "Killingsworth (2021)",
        "what_measured": "Experience sampling in the United States: people repeatedly reported how they felt in real time during the day.",
        "takeaway": "Reported wellbeing kept rising with log income above $75,000 too, with no clear plateau in the main analysis.",
        "tension": "This directly challenged the simplified reading that money stops mattering after one fixed income number.",
        "source": "https://www.pnas.org/doi/10.1073/pnas.2016976118",
    },
    {
        "study": "Kahneman, Killingsworth, Mellers (2023)",
        "what_measured": "An adversarial collaboration re-checking the disagreement between the 2010 and 2021 findings.",
        "takeaway": "For most people, wellbeing still rises with income. For a less happy subgroup, gains flatten earlier.",
        "tension": "The honest synthesis is not 'one side was right'. It is that the result depends on which people and which wellbeing measure you look at.",
        "source": "https://www.pnas.org/doi/10.1073/pnas.2208661120",
    },
]


def write_text(name: str, lines: list[str]) -> None:
    (REPORTS_DIR / name).write_text("\n".join(lines) + "\n", encoding="utf-8")


def fmt(value: float | int | str | None, digits: int = 2) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "n/a"
    if isinstance(value, str):
        return value
    if abs(float(value)) >= 1000:
        return f"{float(value):,.0f}"
    return f"{float(value):.{digits}f}"


def join_countries(df: pd.DataFrame, column: str = "country", limit: int = 5) -> str:
    if df.empty:
        return "n/a"
    return ", ".join(df[column].head(limit).tolist())


def clean_pipe_text(value: str) -> str:
    return str(value).replace(" | ", ", ")


def get_country_row(df: pd.DataFrame, country: str) -> pd.Series:
    return df.loc[df["country"] == country].iloc[0]


def build_confidence_text(delta_r2: float, variant_span: float) -> tuple[str, str]:
    if abs(delta_r2) < 0.02 and variant_span < 0.04:
        return (
            "Confidence increased",
            "The strict single-year analysis stays very close to the old mixed-year version, and nearby years 2023-2022 tell the same story.",
        )
    return (
        "Confidence decreased",
        "The strict single-year validation changed the result enough that the original mixed-year claim now looks too fragile.",
    )


def main() -> None:
    ensure_project_dirs()

    analysis = json.loads((REPORTS_DIR / "analysis_summary.json").read_text(encoding="utf-8"))
    prepare = json.loads((REPORTS_DIR / "prepare_data_summary.json").read_text(encoding="utf-8"))

    year_coverage = pd.read_csv(REPORTS_DIR / "year_coverage.csv")
    correlations = pd.read_csv(REPORTS_DIR / "correlation_table.csv")
    regressions = pd.read_csv(REPORTS_DIR / "regression_results.csv")
    shapes = pd.read_csv(REPORTS_DIR / "model_shape_comparison.csv")
    alt_models = pd.read_csv(REPORTS_DIR / "alternative_models_summary.csv")
    robustness = pd.read_csv(REPORTS_DIR / "robustness_checks.csv")
    continents = pd.read_csv(REPORTS_DIR / "continents_summary.csv")
    residuals = pd.read_csv(REPORTS_DIR / "country_residuals.csv")
    contrasts = pd.read_csv(REPORTS_DIR / "country_contrasts.csv")
    comparison = pd.read_csv(REPORTS_DIR / "latest_vs_single_year_metrics.csv")
    variants = pd.read_csv(REPORTS_DIR / "single_year_variants_comparison.csv")
    dropped = pd.read_csv(REPORTS_DIR / "single_year_dropped_countries.csv")
    dropped_reasons = pd.read_csv(REPORTS_DIR / "single_year_dropped_reason_summary.csv")
    country_main = pd.read_csv(PROCESSED_DIR / "country_single_year.csv")
    country_main = country_main.merge(
        residuals[["country", "expected_happiness", "residual", "abs_residual"]],
        on="country",
        how="left",
    )

    main_year = int(analysis["main_single_year"])
    baseline = robustness.loc[robustness["scenario"] == "baseline"].iloc[0]
    oecd_row = robustness.loc[robustness["scenario"] == "oecd_only"].iloc[0]
    africa_row = robustness.loc[robustness["scenario"] == "africa_only"].iloc[0]
    best_shape = shapes.sort_values("adj_r_squared", ascending=False).iloc[0]
    best_alt = alt_models.sort_values("adj_r_squared", ascending=False).iloc[0]
    std = regressions[regressions["model"] == "multivariate_standardized"].copy()
    std = std[std["variable"] != "const"].sort_values("coefficient", ascending=False)

    main_cmp = comparison.loc[comparison["dataset"] == "single_year_main"].iloc[0]
    latest_cmp = comparison.loc[comparison["dataset"] == "latest_exploratory"].iloc[0]
    variant_span = float(variants["log_r_squared"].max() - variants["log_r_squared"].min())
    recent_years_text = ", ".join(
        f"{int(row.year)} ({int(row.sample_n)})"
        for row in variants.sort_values("year", ascending=False).itertuples(index=False)
    )
    confidence_label, confidence_reason = build_confidence_text(
        float(analysis["latest_vs_single_year_log_r2_delta"]),
        variant_span,
    )

    top_positive = residuals.sort_values("residual", ascending=False).head(5)
    top_negative = residuals.sort_values("residual").head(5)
    top_factors = correlations.sort_values("spearman_r", ascending=False).head(4)
    dropped_table = dropped[["latest_country_name", "latest_available_year", "reason"]].copy()

    comparison_lines = [
        "# Comparison: latest available vs single-year",
        "",
        f"Main strict sample: **{main_year}**. Exploratory benchmark: **latest available by country**.",
        "",
        "| Metric | Latest available | Single-year main |",
        "|---|---:|---:|",
        f"| Number of countries | {int(latest_cmp['sample_n'])} | {int(main_cmp['sample_n'])} |",
        f"| Pearson log GDP vs happiness | {latest_cmp['pearson_log_gdp']:.3f} | {main_cmp['pearson_log_gdp']:.3f} |",
        f"| Spearman log GDP vs happiness | {latest_cmp['spearman_log_gdp']:.3f} | {main_cmp['spearman_log_gdp']:.3f} |",
        f"| Linear R^2 | {latest_cmp['linear_r_squared']:.3f} | {main_cmp['linear_r_squared']:.3f} |",
        f"| Log-model R^2 | {latest_cmp['log_r_squared']:.3f} | {main_cmp['log_r_squared']:.3f} |",
        f"| Top outliers | {clean_pipe_text(latest_cmp['top_outliers'])} | {clean_pipe_text(main_cmp['top_outliers'])} |",
        f"| Top contrasts | {clean_pipe_text(latest_cmp['top_contrasts'])} | {clean_pipe_text(main_cmp['top_contrasts'])} |",
        f"| Main conclusion | {latest_cmp['main_conclusion']} | {main_cmp['main_conclusion']} |",
        "",
        "## Did the conclusion change?",
        "",
        "No, not materially.",
        "",
        f"- The log-model R^2 moved from {latest_cmp['log_r_squared']:.3f} to {main_cmp['log_r_squared']:.3f}.",
        f"- Pearson moved from {latest_cmp['pearson_log_gdp']:.3f} to {main_cmp['pearson_log_gdp']:.3f}.",
        f"- Spearman moved from {latest_cmp['spearman_log_gdp']:.3f} to {main_cmp['spearman_log_gdp']:.3f}.",
        "- The main global pattern survives, but the outlier roster changes slightly because some countries disappear when we stop borrowing older years.",
        "",
        "## Why did some details change?",
        "",
        "- The mixed-year version had 18 extra countries whose last usable observation came from older years.",
        "- Two especially important cases, Afghanistan and Lebanon, disappear in the strict 2024 sample because GDP is missing in the chosen year.",
        "- That is exactly why the single-year version is methodologically cleaner and should be treated as the main evidence base.",
        "",
    ]
    write_text("comparison_latest_vs_single_year.md", comparison_lines)

    coverage_lines = [
        "# Single-year coverage loss",
        "",
        f"Chosen main year: **{main_year}**.",
        "",
        "## Why this year?",
        "",
        f"- Among recent years checked explicitly for the main analysis ({recent_years_text}), {main_year} was the freshest year and also had the largest coverage: {prepare['single_year_main_year_countries']} countries.",
        f"- Older years such as {int(year_coverage.sort_values('countries_available', ascending=False).iloc[0]['year'])} have slightly wider coverage, but they are not as current and are less suitable for the main YouTube claim.",
        "",
        "## Coverage by year",
        "",
        "| Year | Countries available |",
        "|---|---:|",
    ]
    for row in year_coverage.sort_values("year", ascending=False).itertuples(index=False):
        coverage_lines.append(f"| {int(row.year)} | {int(row.countries_available)} |")
    coverage_lines.extend(
        [
            "",
            "## What disappeared from the strict single-year sample?",
            "",
            "| Country | Latest available year | Why dropped |",
            "|---|---:|---|",
        ]
    )
    for row in dropped_table.itertuples(index=False):
        coverage_lines.append(f"| {row.latest_country_name} | {int(row.latest_available_year)} | {row.reason} |")
    coverage_lines.extend(
        [
            "",
            "## Reason summary",
            "",
            "| Reason | Countries |",
            "|---|---:|",
        ]
    )
    for row in dropped_reasons.itertuples(index=False):
        coverage_lines.append(f"| {row.reason} | {int(row.countries)} |")
    coverage_lines.extend(
        [
            "",
            "## Does this affect the conclusion?",
            "",
            "- It affects some named outliers and some country contrasts.",
            f"- It does **not** materially change the headline association: log-model R^2 changes only by {analysis['latest_vs_single_year_log_r2_delta']:+.3f}.",
            "- It does reduce sample breadth, so the strict version is cleaner but a bit narrower.",
            "",
        ]
    )
    write_text("single_year_coverage_loss.md", coverage_lines)

    claim_lines = [
        "# Claim confidence",
        "",
        f"- Overall update: **{confidence_label}**.",
        f"- Why: {confidence_reason}",
        "",
        "| Claim | Confidence / 10 | What supports it now | What limits it | Safe wording |",
        "|---|---:|---|---|---|",
        f"| At country level, richer countries tend to report higher life satisfaction | 9 | In the strict {main_year} sample Pearson(log GDP) = {baseline['pearson_log_gdp']:.3f}, Spearman = {baseline['spearman_log_gdp']:.3f}, log-model R^2 = {baseline['log_r_squared']:.3f} | Cross-section only; not proof of causality; not person-level | In the data, higher national income is usually associated with higher average life satisfaction |",
        f"| The relation shows diminishing returns better than a simple linear income story | 8 | Log GDP fit beats linear GDP: {baseline['log_r_squared']:.3f} vs {baseline['linear_r_squared']:.3f}; best shape = {best_shape['model']} | Shape evidence is descriptive, not a hard causal mechanism | Income gains appear to matter more at lower income levels than at higher ones |",
        f"| There is one universal happiness ceiling by income | 3 | Threshold scan did not clearly beat the simple log model | Threshold results depend on sample, level, and measure | We did not find a robust universal cutoff where happiness simply stops rising |",
        f"| Money matters less inside rich-country clubs like OECD | 8 | OECD-only log-model R^2 = {oecd_row['log_r_squared']:.3f} vs global {baseline['log_r_squared']:.3f} | OECD sample is much smaller and more homogeneous | In richer-country groups, income alone explains less of the variation |",
        f"| Income is the single strongest correlate of happiness | 5 | Income is very strong, but the social-support-only model fits slightly better than the income-only model in this dataset | Measures come from different systems; omitted variables remain | Income is important, but health and social support can be just as important or more |",
        f"| Country-level results can be transferred to individual people | 1 | None; this is exactly what the data structure does not justify | Ecological fallacy risk is high | Country averages do not automatically describe what happens to each person |",
        "",
    ]
    write_text("claim_confidence.md", claim_lines)

    video_lines = [
        "# Video angles",
        "",
        "1. Деньги делают счастливее. Но только если мы перестанем жульничать с годами.",
        "2. Мы убрали methodological loophole: что осталось от связи денег и счастья в одном и том же 2024 году?",
        "3. Почему в OECD деньги работают слабее, чем в мировом графике?",
        "4. Что сильнее связано со счастьем: доход или социальная поддержка?",
        "5. Можно ли купить счастье, если даже у стран с похожим доходом разрыв огромный?",
        "6. Почему Mozambique и Nicaragua ломают простую историю про бедность и несчастье?",
        "7. Есть ли потолок счастья по доходу, или это просто красивая легенда?",
        "",
    ]
    write_text("video_angles.md", video_lines)

    shorts_lines = [
        "# Shorts ideas",
        "",
    ]
    shorts_payload = [
        ("Мы пересобрали весь график только на 2024", ["Больше нельзя смешивать 2015 и 2024", "В строгом срезе осталось 135 стран", "Связь денег и счастья почти не исчезла", "Значит, эффект не был артефактом старых лет"], "01_happiness_vs_income_country.png"),
        ("Логарифм победил обычный доход", ["Линейная модель объясняет меньше", "Лог-модель лучше ловит форму связи", "Это и есть история про diminishing returns"], "02_log_income_vs_happiness.png"),
        ("Социальная поддержка иногда сильнее денег", ["В single-factor модели support fit выше income-only", "Деньги важны", "Но они не монополисты счастья"], "05_factors_comparison.png"),
        ("В OECD деньги работают слабее", ["Глобально связь сильная", "В богатом клубе она заметно слабее", "Когда база закрыта, важнее становятся другие факторы"], "oecd_vs_world.png"),
        ("Мы не нашли честный universal threshold", ["Алгоритм искал breakpoint", "Но piecewise почти не выиграл", "Красивая цифра для заголовка не всегда честная"], "06_income_threshold_check.png"),
        ("Какие страны счастливее, чем предсказывают деньги", ["Mozambique и Nicaragua заметно выше линии", "Значит, кроме денег работает что-то еще", "Это не магия, а повод смотреть на support и institutions"], "outliers.png"),
        ("Какие страны проваливаются ниже income-model", ["Botswana, Egypt, Sri Lanka сильно ниже ожиданий", "Высокий доход сам по себе не гарантирует счастье", "Среда и кризисы ломают простую формулу"], "less_happy_than_income_predicts.png"),
        ("Что пропало, когда мы запретили mixed-years", ["Из strict sample исчезли 18 стран", "Чаще всего просто не было наблюдения в 2024", "Это меняет отдельные кейсы, но не главный глобальный паттерн"], "robustness_before_after.png"),
        ("2024, 2023 и 2022 говорят примерно одно и то же", ["Мы проверили соседние годы", "Основной вывод не развалился", "Это добавляет уверенности"], "03_diminishing_returns.png"),
        ("Самая честная финальная формулировка", ["Доход обычно связан с более высокой удовлетворенностью жизнью", "Но не одинаково во всех странах", "И это не доказательство причинности"], "07_key_takeaway_chart.png"),
    ]
    for idx, (hook, тезисы, chart) in enumerate(shorts_payload, start=1):
        shorts_lines.extend(
            [
                f"## {idx}. {hook}",
                "",
                f"- Хук: {hook}",
            ]
        )
        for тезис in тезисы:
            shorts_lines.append(f"- Тезис: {тезис}")
        shorts_lines.extend(
            [
                f"- График: `{chart}`",
                "- Финал: ссылка на полный ролик.",
                "",
            ]
        )
    write_text("shorts_ideas.md", shorts_lines)

    def pair_section(
        title: str,
        subtitle: str,
        country_a: str,
        country_b: str,
        why_best: str,
    ) -> list[str]:
        a = get_country_row(country_main, country_a)
        b = get_country_row(country_main, country_b)
        income_diff = abs(a["gdp_per_capita_ppp"] - b["gdp_per_capita_ppp"])
        happiness_diff = abs(a["happiness_score"] - b["happiness_score"])
        income_ratio = max(a["gdp_per_capita_ppp"], b["gdp_per_capita_ppp"]) / min(a["gdp_per_capita_ppp"], b["gdp_per_capita_ppp"])
        return [
            f"## {title}",
            "",
            subtitle,
            "",
            f"**{country_a}**",
            f"- GDP per capita PPP: {fmt(a['gdp_per_capita_ppp'], 0)}",
            f"- Happiness: {fmt(a['happiness_score'], 3)}",
            f"- Residual vs income-model: {fmt(a['residual'], 3)}",
            "",
            f"**{country_b}**",
            f"- GDP per capita PPP: {fmt(b['gdp_per_capita_ppp'], 0)}",
            f"- Happiness: {fmt(b['happiness_score'], 3)}",
            f"- Residual vs income-model: {fmt(b['residual'], 3)}",
            "",
            f"- Разница по доходу: {fmt(income_diff, 0)}",
            f"- Во сколько раз доход выше: {income_ratio:.2f}x",
            f"- Разница по счастью: {fmt(happiness_diff, 3)}",
            f"- Почему это хороший пример: {why_best}",
            "",
        ]

    def single_country_section(
        title: str,
        country: str,
        why_best: str,
    ) -> list[str]:
        row = get_country_row(country_main, country)
        return [
            f"## {title}",
            "",
            f"**{country}**",
            f"- GDP per capita PPP: {fmt(row['gdp_per_capita_ppp'], 0)}",
            f"- Happiness: {fmt(row['happiness_score'], 3)}",
            f"- Expected happiness from income-model: {fmt(row['expected_happiness'], 3)}",
            f"- Residual: {fmt(row['residual'], 3)}",
            f"- Почему это хороший пример: {why_best}",
            "",
        ]

    best_examples_lines = [
        "# Best country examples for the video",
        "",
        f"Все примеры ниже взяты из строгого single-year dataset за {main_year} год. Это важно: здесь нет смешивания 2017, 2021 и 2024 в одном главном выводе.",
        "",
        "## Как читать эти примеры",
        "",
        "- Сначала идут пары для объяснения общего паттерна: на низких доходах рост денег обычно связан с заметным ростом счастья.",
        "- Потом идут пары для diminishing returns: среди уже богатых стран большая разница в доходе часто связана лишь с маленькой разницей в счастье.",
        "- В конце идут нарушения закономерности: лучшие кейсы, где простая формула 'больше денег = больше счастья' ломается.",
        "- Швеция, Норвегия и Уругвай не вынесены в центр, потому что по этому датасету нашлись более сильные и более наглядные пары.",
        "",
    ]
    best_examples_lines.extend(
        pair_section(
            "1. Самый чистый low-income пример: Togo vs Algeria",
            "Иллюстрация для фразы: «На низких доходах рост денег действительно связан с ростом счастья».",
            "Togo",
            "Algeria",
            "Обе страны сидят почти ровно на income-model, поэтому это очень чистый учебный пример. Доход выше примерно в 5.24 раза, а счастье выше на 1.256 пункта. Здесь меньше риска, что зрителя унесет в историю про отдельный outlier.",
        )
    )
    best_examples_lines.extend(
        pair_section(
            "2. Самый драматичный low-income пример: Malawi vs Libya",
            "Иллюстрация для той же идеи, но уже в более ярком виде.",
            "Malawi",
            "Libya",
            "Пара очень сильная визуально: доход выше примерно в 7.70 раза, а happiness выше на 2.560 пункта. Это не самый чистый академический пример, зато один из самых зрительских.",
        )
    )
    best_examples_lines.extend(
        pair_section(
            "3. Самый чистый diminishing-returns пример: Canada vs Ireland",
            "Иллюстрация для фразы: «Когда страна уже богатая, дополнительные деньги связаны с гораздо меньшим ростом счастья».",
            "Canada",
            "Ireland",
            "Обе страны уже богатые. Доход в Ireland примерно в 2.10 раза выше, но happiness отличается всего на 0.086 пункта. Это очень удобный и честный пример того, как при высоких доходах прибавка по деньгам уже слабо переводится в прибавку по счастью.",
        )
    )
    best_examples_lines.extend(
        pair_section(
            "4. Самый яркий diminishing-returns пример: Saudi Arabia vs Singapore",
            "Еще одна очень сильная пара для объяснения насыщения эффекта.",
            "Saudi Arabia",
            "Singapore",
            "Доход у Singapore выше примерно в 2.11 раза, а happiness практически не отличается: разница всего 0.035. Это один из самых наглядных кейсов в таблице, хотя Singapore сам по себе слегка ниже линии модели, и это стоит проговорить в озвучке.",
        )
    )
    best_examples_lines.extend(
        pair_section(
            "5. Богаче почти в 3 раза, а счастье выше меньше чем на полбалла: Poland vs Luxembourg",
            "Запасной rich-country пример, если нужен европейский кейс.",
            "Poland",
            "Luxembourg",
            "Доход у Luxembourg выше примерно в 2.85 раза, но happiness выше только на 0.449 пункта. Это не такой экстремальный кейс, как Canada vs Ireland, зато он хорошо работает как второй пример для закрепления diminishing returns.",
        )
    )
    best_examples_lines.extend(
        pair_section(
            "6. Самый сильный контрпример к наивной формуле: Mozambique vs Botswana",
            "Иллюстрация для фразы: «Деньги важны, но они не объясняют все».",
            "Mozambique",
            "Botswana",
            "Это почти готовый сюжетный поворот. Botswana богаче примерно в 12.04 раза, но happiness там ниже на 1.752 пункта. После такой пары зрителю уже невозможно честно продать примитивную идею, что доход сам все объясняет.",
        )
    )
    best_examples_lines.extend(
        single_country_section(
            "7. Лучший positive outlier: Mozambique",
            "Mozambique",
            "Очень бедная страна, но счастье заметно выше прогноза модели. Expected happiness около 3.773, фактическое 5.190, residual +1.417. Это лучший пример того, что некоторые страны заметно счастливее, чем им «разрешает» их доход.",
        )
    )
    best_examples_lines.extend(
        single_country_section(
            "8. Лучший negative outlier: Botswana",
            "Botswana",
            "Для своей экономики Botswana выглядит очень низко по happiness. Модель ждала около 5.704, а фактически страна на 3.438, residual -2.266. Это, вероятно, самый сильный единичный пример того, что деньги не гарантируют высокий результат.",
        )
    )
    write_text("best_country_examples.md", best_examples_lines)

    climate_df = country_main[
        ["country", "code", "world_region", "happiness_score", "log_gdp_per_capita", "gdp_per_capita_ppp", "climate_temp_mean_1991_2020"]
    ].dropna(subset=["happiness_score", "climate_temp_mean_1991_2020"]).copy()
    climate_df["climate_temp_sq"] = climate_df["climate_temp_mean_1991_2020"] ** 2
    climate_df.to_csv(REPORTS_DIR / "climate_happiness_country_sample.csv", index=False)

    climate_lines = [
        "# Climate and happiness check",
        "",
        f"Dataset: strict single-year sample for {main_year}.",
        "",
    ]
    if climate_df.empty:
        climate_lines.extend(
            [
                "Climate check could not be computed because the climate proxy is missing.",
                "",
            ]
        )
    else:
        temp_rank = climate_df["climate_temp_mean_1991_2020"].rank(method="first")
        climate_df["temp_group"] = pd.qcut(
            temp_rank,
            q=4,
            labels=["Coolest quartile", "Cool-mid quartile", "Warm-mid quartile", "Warmest quartile"],
        )
        pearson_r, pearson_p = stats.pearsonr(climate_df["climate_temp_mean_1991_2020"], climate_df["happiness_score"])
        spearman_r, spearman_p = stats.spearmanr(climate_df["climate_temp_mean_1991_2020"], climate_df["happiness_score"])

        climate_only = sm.OLS(
            climate_df["happiness_score"],
            sm.add_constant(climate_df[["climate_temp_mean_1991_2020"]]),
        ).fit()
        climate_plus_income = sm.OLS(
            climate_df["happiness_score"],
            sm.add_constant(climate_df[["climate_temp_mean_1991_2020", "log_gdp_per_capita"]]),
        ).fit()
        climate_quad = sm.OLS(
            climate_df["happiness_score"],
            sm.add_constant(climate_df[["climate_temp_mean_1991_2020", "climate_temp_sq", "log_gdp_per_capita"]]),
        ).fit()

        temp_groups = (
            climate_df.groupby("temp_group", observed=False)
            .agg(
                sample_n=("country", "count"),
                mean_temp_c=("climate_temp_mean_1991_2020", "mean"),
                mean_happiness=("happiness_score", "mean"),
                median_gdp=("gdp_per_capita_ppp", "median"),
            )
            .reset_index()
        )
        temp_groups.to_csv(REPORTS_DIR / "climate_happiness_groups.csv", index=False)

        hottest = climate_df.nlargest(5, "climate_temp_mean_1991_2020")[
            ["country", "climate_temp_mean_1991_2020", "happiness_score"]
        ]
        coldest = climate_df.nsmallest(5, "climate_temp_mean_1991_2020")[
            ["country", "climate_temp_mean_1991_2020", "happiness_score"]
        ]

        if climate_plus_income.pvalues.get("climate_temp_mean_1991_2020", np.nan) < 0.05:
            controlled_takeaway = "После контроля дохода средняя температура все еще показывает статистически заметную связь с happiness."
        else:
            controlled_takeaway = "После контроля дохода отдельный вклад средней температуры уже не выглядит статистически устойчивым."

        if climate_quad.pvalues.get("climate_temp_sq", np.nan) < 0.05:
            shape_takeaway = "Квадратичный член намекает, что связь может быть нелинейной."
        else:
            shape_takeaway = "Явной нелинейной формы по одной только температуре мы не видим."

        climate_lines.extend(
            [
                f"- Countries in climate check: {len(climate_df)}.",
                f"- Climate proxy: mean annual surface temperature averaged over 1991-2020.",
                f"- Pearson(temp, happiness): {pearson_r:.3f} (p={pearson_p:.4g})",
                f"- Spearman(temp, happiness): {spearman_r:.3f} (p={spearman_p:.4g})",
                f"- Climate-only model R^2: {climate_only.rsquared:.3f}",
                f"- Climate + log GDP model R^2: {climate_plus_income.rsquared:.3f}",
                f"- Climate coefficient after income control: {climate_plus_income.params['climate_temp_mean_1991_2020']:.3f} (p={climate_plus_income.pvalues['climate_temp_mean_1991_2020']:.4g})",
                f"- Quadratic climate term p-value: {climate_quad.pvalues['climate_temp_sq']:.4g}",
                "",
                "## What this means",
                "",
                f"- {controlled_takeaway}",
                f"- {shape_takeaway}",
                "- Climate should be treated as context, not as a clean causal driver here: richer countries are often cooler on average, so climate and development are partly entangled.",
                "",
                "## Temperature quartiles",
                "",
                "| Group | Countries | Mean temp °C | Mean happiness | Median GDP PPP |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for row in temp_groups.itertuples(index=False):
            climate_lines.append(
                f"| {row.temp_group} | {int(row.sample_n)} | {row.mean_temp_c:.2f} | {row.mean_happiness:.3f} | {row.median_gdp:,.0f} |"
            )
        climate_lines.extend(
            [
                "",
                "## Coldest countries in the 135-country sample",
                "",
            ]
        )
        for row in coldest.itertuples(index=False):
            climate_lines.append(
                f"- {row.country}: {row.climate_temp_mean_1991_2020:.2f} °C, happiness {row.happiness_score:.3f}"
            )
        climate_lines.extend(
            [
                "",
                "## Warmest countries in the 135-country sample",
                "",
            ]
        )
        for row in hottest.itertuples(index=False):
            climate_lines.append(
                f"- {row.country}: {row.climate_temp_mean_1991_2020:.2f} °C, happiness {row.happiness_score:.3f}"
            )
        climate_lines.extend(
            [
                "",
                "## Safe wording for the video",
                "",
                "- В этих данных самые теплые страны в среднем часто счастливее не выглядят.",
                "- Но климат здесь нельзя отделить от дохода, институтов, региона и истории развития.",
                "- Поэтому по этому тесту климат скорее фон, чем главный объяснитель счастья.",
                "",
            ]
        )
    write_text("climate_happiness_check.md", climate_lines)

    summary_lines = [
        "# Research summary",
        "",
        "## Главный вопрос",
        "",
        "Правда ли деньги делают людей счастливее, если смотреть на данные максимально честно и не смешивать разные годы в одном главном country-level выводе?",
        "",
        "## Какие данные использовали",
        "",
        "- World Happiness Report / Gallup: happiness score, social support, healthy life contribution, freedom, corruption, generosity.",
        "- Our World in Data / World Bank style macro indicators: GDP per capita PPP, life expectancy, unemployment, inflation, Gini where available.",
        f"- Главный country-level dataset теперь: строгий cross-section за {main_year} год, {int(main_cmp['sample_n'])} стран.",
        f"- Старый latest-available dataset сохранен как exploratory benchmark, {int(latest_cmp['sample_n'])} стран.",
        "",
        "## Что получилось",
        "",
        f"- В строгом {main_year} срезе связь между log GDP и happiness остается сильной: Pearson {baseline['pearson_log_gdp']:.3f}, Spearman {baseline['spearman_log_gdp']:.3f}.",
        f"- Log-модель объясняет заметно больше, чем простая линейная модель: R^2 {baseline['log_r_squared']:.3f} против {baseline['linear_r_squared']:.3f}.",
        f"- Лучшая форма в наборе shape-моделей: {best_shape['model']}.",
        f"- Лучшая альтернативная модель: {best_alt['label']} с adjusted R^2 {best_alt['adj_r_squared']:.3f}.",
        f"- В multivariate-модели income сохраняется, но social support сильнее: standardized {std.loc[std['variable'] == 'whr_social_support_contribution', 'coefficient'].iloc[0]:.3f} против {std.loc[std['variable'] == 'log_gdp_per_capita', 'coefficient'].iloc[0]:.3f}.",
        f"- В OECD связь слабее: R^2 {oecd_row['log_r_squared']:.3f}. В Africa тоже слабее: R^2 {africa_row['log_r_squared']:.3f}.",
        "",
        "## Single-year validation",
        "",
        f"- Почему это надежнее: все страны в главном выводе относятся к одному и тому же году, {main_year}. Больше нет скрытого смешивания 2015, 2019, 2021 и 2024 в одной точке сравнения.",
        f"- Почему выбран именно {main_year}: среди свежих лет 2024-2023-2022 он дает наибольшее покрытие ({prepare['single_year_main_year_countries']} стран) и при этом остается самым новым.",
        f"- Изменились ли выводы: нет, в главном смысле не изменились. Log R^2 было {latest_cmp['log_r_squared']:.3f} в mixed-years и стало {main_cmp['log_r_squared']:.3f} в strict single-year.",
        "- Что усилилось: уверенность, что глобальная связь не держалась только на артефакте старых наблюдений.",
        "- Что ослабло: уверенность в некоторых конкретных outlier-кейсах, потому что часть стран исчезла из строгого 2024 среза.",
        f"- Проверка соседних лет тоже стабильна: R^2 в 2024 = {variants.loc[variants['year'] == 2024, 'log_r_squared'].iloc[0]:.3f}, в 2023 = {variants.loc[variants['year'] == 2023, 'log_r_squared'].iloc[0]:.3f}, в 2022 = {variants.loc[variants['year'] == 2022, 'log_r_squared'].iloc[0]:.3f}.",
        "",
        "## Что точно можно сказать",
        "",
        "- В данных более высокий национальный доход обычно связан с более высокой удовлетворенностью жизнью.",
        "- Эта связь лучше выглядит как log-связь, а не как простая линейная линия.",
        "- Связь не одинаковая во всех группах стран: внутри OECD и отдельных регионов доход объясняет заметно меньше.",
        "- Здоровье и особенно социальная поддержка могут быть не менее важны, чем доход.",
        f"- Есть устойчивые исключения: выше income-model особенно заметны {join_countries(top_positive)}, ниже — {join_countries(top_negative)}.",
        "",
        "## Чего нельзя утверждать",
        "",
        "- Что деньги автоматически и напрямую причинно делают каждого человека счастливее.",
        "- Что существует одна универсальная зарплата или сумма, после которой счастье перестает расти.",
        "- Что country-level график можно без потерь перенести на уровень отдельных людей.",
        "- Что любой outlier объясняется одним фактором вроде support или health.",
        "",
        "## Где данные ограничены",
        "",
        f"- Строгий single-year sample меньше mixed-years: {int(main_cmp['sample_n'])} против {int(latest_cmp['sample_n'])}.",
        f"- Из строгого {main_year} анализа выпали {len(dropped)} стран.",
        "- Gini coverage слабое, поэтому выводы про inequality намного менее надежны.",
        "- Это cross-section, а не causal design.",
        "- Источники объединяют разные системы измерения, поэтому часть шума и систематической ошибки неизбежна.",
        "",
        "## Самые сильные графики для ролика",
        "",
        "- `01_happiness_vs_income_country.png`",
        "- `02_log_income_vs_happiness.png`",
        "- `03_diminishing_returns.png`",
        "- `05_factors_comparison.png`",
        "- `outliers.png`",
        "- `oecd_vs_world.png`",
        "- `07_key_takeaway_chart.png`",
        "",
        "## Возможные хуки для YouTube",
        "",
        "- Деньги делают счастливее. Но только если сначала починить методологию.",
        "- Мы убрали главный statistical loophole. Вывод выжил или умер?",
        "- После какой суммы счастье перестает расти? Возможно, это был миф не про данные, а про плохое чтение данных.",
        "- Почему в богатых странах деньги работают слабее, чем на мировом графике?",
        "- Что сильнее связано со счастьем: доход, здоровье или люди вокруг?",
        "",
        "## Идеи для Shorts",
        "",
        "- Пересобрали график только на одном году: что поменялось?",
        "- Почему логарифм дохода честнее обычной зарплаты.",
        "- OECD ломает простую формулу 'больше денег = больше счастья'.",
        "- Страны счастливее, чем им 'разрешает' их экономика.",
        "- Страны богаче, чем их уровень счастья.",
        "",
        "## Список источников",
        "",
        "- World Happiness Report figure data: https://files.worldhappiness.report/WHR25_Data_Figure_2.1.xlsx",
        "- Our World in Data happiness overview: https://ourworldindata.org/happiness-and-life-satisfaction",
        "- World Bank API: https://api.worldbank.org/",
        "",
        "## Научные статьи про 'потолок счастья'",
        "",
    ]
    for paper in PAPER_NOTES:
        summary_lines.extend(
            [
                f"### {paper['study']}",
                "",
                f"- Что измеряли: {paper['what_measured']}",
                f"- Вывод: {paper['takeaway']}",
                f"- Где противоречие: {paper['tension']}",
                f"- Источник: {paper['source']}",
                "",
            ]
        )
    write_text("research_summary.md", summary_lines)

    phase3_lines = [
        "# Phase 3 summary",
        "",
        f"- Main analysis is now the strict {main_year} single-year cross-section.",
        f"- Sample size: {int(main_cmp['sample_n'])} countries.",
        f"- Exploratory latest-available benchmark kept separately: {int(latest_cmp['sample_n'])} countries.",
        f"- Headline relation survived the methodology fix: Pearson(log GDP) {main_cmp['pearson_log_gdp']:.3f}, log-model R^2 {main_cmp['log_r_squared']:.3f}.",
        f"- Confidence update: {confidence_label}.",
        f"- Strong positive outliers: {join_countries(top_positive)}.",
        f"- Strong negative outliers: {join_countries(top_negative)}.",
        f"- Strong contrasts for the video: {main_cmp['top_contrasts']}.",
        "",
    ]
    write_text("phase3_summary.md", phase3_lines)

    print("Report notes generated.")


if __name__ == "__main__":
    main()
