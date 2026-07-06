from __future__ import annotations

from pathlib import Path

import pandas as pd
import numpy as np

from common import (
    PROCESSED_DIR,
    RAW_DIR,
    REPORTS_DIR,
    ensure_project_dirs,
    latest_by_country,
    normalize_country_name,
    read_world_bank_indicator,
    save_json,
)


def build_country_lookup(owid_gdp: pd.DataFrame) -> tuple[dict[str, str], dict[str, str]]:
    lookup_code = {}
    lookup_name = {}
    for row in (
        owid_gdp[["Entity", "Code"]]
        .dropna()
        .drop_duplicates()
        .itertuples(index=False)
    ):
        normalized = normalize_country_name(row.Entity)
        lookup_code[normalized] = row.Code
        lookup_name[normalized] = row.Entity
    return lookup_code, lookup_name


def main() -> None:
    ensure_project_dirs()

    whr = pd.read_excel(RAW_DIR / "whr_figure_2_1.xlsx").rename(
        columns={
            "Year": "year",
            "Rank": "rank",
            "Country name": "country",
            "Ladder score": "ladder_score",
            "Explained by: Log GDP per capita": "whr_log_gdp_contribution",
            "Explained by: Social support": "whr_social_support_contribution",
            "Explained by: Healthy life expectancy": "whr_healthy_life_contribution",
            "Explained by: Freedom to make life choices": "whr_freedom_contribution",
            "Explained by: Generosity": "whr_generosity_contribution",
            "Explained by: Perceptions of corruption": "whr_corruption_contribution",
            "Dystopia + residual": "whr_dystopia_residual",
        }
    )
    whr["country_norm"] = whr["country"].map(normalize_country_name)

    owid_happiness = pd.read_csv(RAW_DIR / "owid_happiness_cantril.csv")
    owid_gdp = pd.read_csv(RAW_DIR / "owid_gdp_vs_happiness.csv")
    owid_gini = pd.read_csv(RAW_DIR / "owid_gini.csv")
    owid_share_happy = pd.read_csv(RAW_DIR / "owid_share_happy.csv")
    owid_temp_path = RAW_DIR / "owid_avg_surface_temp.csv"
    if owid_temp_path.exists():
        owid_temp = pd.read_csv(owid_temp_path)
    else:
        owid_temp = pd.DataFrame(columns=["Entity", "Code", "Year", "Average annual surface temperature"])

    code_lookup, display_lookup = build_country_lookup(owid_gdp)
    whr["code"] = whr["country_norm"].map(code_lookup)
    whr["country_display"] = whr["country_norm"].map(display_lookup).fillna(whr["country"])

    wb_gdp = read_world_bank_indicator(RAW_DIR / "world_bank_gdp_ppp_constant.json", "wb_gdp_per_capita_ppp")
    wb_unemployment = read_world_bank_indicator(RAW_DIR / "world_bank_unemployment.json", "wb_unemployment_rate")
    wb_life = read_world_bank_indicator(RAW_DIR / "world_bank_life_expectancy.json", "wb_life_expectancy")
    wb_inflation = read_world_bank_indicator(RAW_DIR / "world_bank_inflation.json", "wb_inflation")

    wb = wb_gdp.merge(wb_unemployment, how="outer", on=["country", "code", "year"])
    wb = wb.merge(wb_life, how="outer", on=["country", "code", "year"])
    wb = wb.merge(wb_inflation, how="outer", on=["country", "code", "year"])

    country_panel = whr.merge(
        owid_happiness.rename(
            columns={
                "Entity": "owid_country_name",
                "Code": "code",
                "Year": "year",
                "Self-reported life satisfaction": "owid_self_reported_life_satisfaction",
            }
        ),
        how="left",
        on=["code", "year"],
    )
    country_panel = country_panel.merge(
        owid_gdp.rename(
            columns={
                "Entity": "owid_country_name_gdp",
                "Code": "code",
                "Year": "year",
                "Life satisfaction": "owid_life_satisfaction",
                "GDP per capita": "owid_gdp_per_capita",
                "World region according to OWID": "world_region",
            }
        ),
        how="left",
        on=["code", "year"],
    )
    country_panel = country_panel.merge(
        owid_gini.rename(
            columns={
                "Code": "code",
                "Year": "year",
                "Gini coefficient": "owid_gini",
            }
        )[["code", "year", "owid_gini"]],
        how="left",
        on=["code", "year"],
    )
    country_panel = country_panel.merge(
        owid_share_happy.rename(
            columns={
                "Code": "code",
                "Year": "year",
                "Happiness: Happy": "owid_happy_share",
            }
        )[["code", "year", "owid_happy_share"]],
        how="left",
        on=["code", "year"],
    )
    if not owid_temp.empty:
        temp_yearly = owid_temp.rename(
            columns={
                "Code": "code",
                "Year": "year",
                "Average surface temperature": "owid_avg_surface_temp",
            }
        )[["code", "year", "owid_avg_surface_temp"]]
        temp_climate = (
            temp_yearly[
                temp_yearly["year"].between(1991, 2020)
                & temp_yearly["owid_avg_surface_temp"].notna()
            ]
            .groupby("code", as_index=False)["owid_avg_surface_temp"]
            .mean()
            .rename(columns={"owid_avg_surface_temp": "climate_temp_mean_1991_2020"})
        )
        country_panel = country_panel.merge(temp_yearly, how="left", on=["code", "year"])
        country_panel = country_panel.merge(temp_climate, how="left", on="code")
    else:
        country_panel["owid_avg_surface_temp"] = np.nan
        country_panel["climate_temp_mean_1991_2020"] = np.nan
    country_panel = country_panel.merge(
        wb.rename(columns={"country": "wb_country"}),
        how="left",
        on=["code", "year"],
    )

    country_panel["country"] = (
        country_panel["country_display"]
        .fillna(country_panel["owid_country_name"])
        .fillna(country_panel["wb_country"])
        .fillna(country_panel["country"])
    )
    country_panel["happiness_score"] = country_panel["ladder_score"].fillna(country_panel["owid_life_satisfaction"])
    country_panel["gdp_per_capita_ppp"] = country_panel["wb_gdp_per_capita_ppp"].fillna(country_panel["owid_gdp_per_capita"])
    country_panel["log_gdp_per_capita"] = country_panel["gdp_per_capita_ppp"].where(
        country_panel["gdp_per_capita_ppp"] > 0
    ).map(lambda x: None if pd.isna(x) else float(np.log(x)))

    country_panel = country_panel[
        [
            "year",
            "country",
            "code",
            "world_region",
            "rank",
            "happiness_score",
            "ladder_score",
            "owid_self_reported_life_satisfaction",
            "owid_life_satisfaction",
            "gdp_per_capita_ppp",
            "log_gdp_per_capita",
            "wb_gdp_per_capita_ppp",
            "owid_gdp_per_capita",
            "wb_unemployment_rate",
            "wb_life_expectancy",
            "wb_inflation",
            "owid_gini",
            "owid_happy_share",
            "owid_avg_surface_temp",
            "climate_temp_mean_1991_2020",
            "whr_log_gdp_contribution",
            "whr_social_support_contribution",
            "whr_healthy_life_contribution",
            "whr_freedom_contribution",
            "whr_generosity_contribution",
            "whr_corruption_contribution",
            "whr_dystopia_residual",
        ]
    ].sort_values(["year", "country"])

    country_panel = country_panel[country_panel["code"].notna()].reset_index(drop=True)

    country_latest = latest_by_country(country_panel, ["happiness_score", "gdp_per_capita_ppp"]).copy()
    country_latest["income_group"] = pd.qcut(
        country_latest["gdp_per_capita_ppp"],
        q=4,
        labels=["Lower income sample", "Lower-middle sample", "Upper-middle sample", "Higher income sample"],
        duplicates="drop",
    )

    coverage = (
        country_panel[["year", "code", "happiness_score", "gdp_per_capita_ppp"]]
        .dropna()
        .groupby("year", as_index=False)["code"]
        .nunique()
        .rename(columns={"code": "countries_available"})
        .sort_values("year")
    )
    recent_candidates = coverage[coverage["year"].isin([2024, 2023, 2022])].sort_values(
        ["countries_available", "year"], ascending=[False, False]
    )
    if recent_candidates.empty:
        main_year = int(coverage.sort_values(["countries_available", "year"], ascending=[False, False]).iloc[0]["year"])
    else:
        main_year = int(recent_candidates.iloc[0]["year"])

    country_single_year = (
        country_panel[
            (country_panel["year"] == main_year)
            & country_panel["happiness_score"].notna()
            & country_panel["gdp_per_capita_ppp"].notna()
        ]
        .copy()
        .sort_values("country")
        .reset_index(drop=True)
    )
    country_single_year["income_group"] = pd.qcut(
        country_single_year["gdp_per_capita_ppp"],
        q=4,
        labels=["Lower income sample", "Lower-middle sample", "Upper-middle sample", "Higher income sample"],
        duplicates="drop",
    )

    latest_lookup = country_latest[["code", "country", "year"]].rename(
        columns={"year": "latest_available_year", "country": "latest_country_name"}
    )
    chosen_year_rows = country_panel[country_panel["year"] == main_year][
        ["code", "country", "happiness_score", "gdp_per_capita_ppp"]
    ].copy()
    chosen_year_rows["chosen_year_country_present"] = True
    chosen_year_rows["missing_happiness_in_chosen_year"] = chosen_year_rows["happiness_score"].isna()
    chosen_year_rows["missing_gdp_in_chosen_year"] = chosen_year_rows["gdp_per_capita_ppp"].isna()

    dropped_from_single_year = latest_lookup.merge(chosen_year_rows, how="left", on="code")
    dropped_from_single_year = dropped_from_single_year[
        ~dropped_from_single_year["code"].isin(country_single_year["code"])
    ].copy()
    dropped_from_single_year["reason"] = dropped_from_single_year.apply(
        lambda row: (
            "No observation in chosen year"
            if pd.isna(row["chosen_year_country_present"])
            else "Missing happiness and GDP in chosen year"
            if bool(row["missing_happiness_in_chosen_year"]) and bool(row["missing_gdp_in_chosen_year"])
            else "Missing happiness in chosen year"
            if bool(row["missing_happiness_in_chosen_year"])
            else "Missing GDP in chosen year"
            if bool(row["missing_gdp_in_chosen_year"])
            else "Excluded after strict single-year filter"
        ),
        axis=1,
    )
    dropped_from_single_year = dropped_from_single_year[
        ["code", "latest_country_name", "latest_available_year", "reason"]
    ].sort_values(["latest_available_year", "latest_country_name"])

    unmatched = sorted(whr.loc[whr["code"].isna(), "country"].dropna().unique().tolist())

    country_panel.to_csv(PROCESSED_DIR / "country_panel.csv", index=False)
    country_latest.to_csv(PROCESSED_DIR / "country_latest.csv", index=False)
    country_single_year.to_csv(PROCESSED_DIR / "country_single_year.csv", index=False)
    coverage.to_csv(REPORTS_DIR / "year_coverage.csv", index=False)
    dropped_from_single_year.to_csv(REPORTS_DIR / "single_year_dropped_countries.csv", index=False)
    save_json(
        REPORTS_DIR / "prepare_data_summary.json",
        {
            "country_panel_rows": int(len(country_panel)),
            "country_latest_rows": int(len(country_latest)),
            "country_single_year_rows": int(len(country_single_year)),
            "year_min": int(country_panel["year"].min()),
            "year_max": int(country_panel["year"].max()),
            "global_max_coverage_year": int(coverage.sort_values(["countries_available", "year"], ascending=[False, False]).iloc[0]["year"]),
            "global_max_coverage_countries": int(coverage["countries_available"].max()),
            "single_year_main_year": main_year,
            "single_year_main_year_countries": int(len(country_single_year)),
            "recent_year_candidates_checked": recent_candidates.to_dict(orient="records"),
            "dropped_from_single_year_count": int(len(dropped_from_single_year)),
            "matched_country_codes": int(country_panel["code"].nunique()),
            "unmatched_whr_country_names": unmatched,
            "individual_level_microdata_detected": any(
                Path(path).exists()
                for path in [
                    RAW_DIR / "wvs_wave7.csv",
                    RAW_DIR / "ess_microdata.csv",
                ]
            ),
            "notes": [
                "Main country-level panel uses World Happiness Report + World Bank + Our World in Data.",
                "World Happiness easy-download file contains factor contributions, not raw Gallup micro-variables.",
                "No automatic person-level microdata were used in this run.",
                "country_single_year.csv is the strict same-year cross-section for the freshest recent year with the best coverage among 2024/2023/2022.",
                "climate_temp_mean_1991_2020 is a climate proxy built as the 1991-2020 mean of country-level annual surface temperature from OWID/ERA5.",
            ],
        },
    )
    print(f"Prepared country_panel.csv with {len(country_panel)} rows")
    print(f"Prepared country_latest.csv with {len(country_latest)} rows")
    print(f"Prepared country_single_year.csv for {main_year} with {len(country_single_year)} rows")


if __name__ == "__main__":
    main()
