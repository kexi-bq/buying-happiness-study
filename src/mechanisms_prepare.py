from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from common import PROCESSED_DIR, RAW_DIR, REPORTS_DIR, ensure_project_dirs, save_json


PERSON_FILE_CANDIDATES = [
    ("wvs", RAW_DIR / "wvs_wave7.csv"),
    ("ess", RAW_DIR / "ess_microdata.csv"),
]


PATTERN_MAP = {
    "life_satisfaction": [r"life.?satisfaction", r"satisfaction.*life", r"stflife", r"life_sat"],
    "happiness": [r"\bhappy\b", r"happiness"],
    "income_group": [r"income", r"hinctnta", r"decile", r"income_group"],
    "financial_stress": [r"make ends meet", r"financial", r"difficulty.*income", r"bill", r"debt", r"money problems"],
    "freedom_control": [r"control.*life", r"freedom", r"free choice"],
    "health": [r"health", r"hlth"],
    "employment_status": [r"employment", r"work status", r"main activity", r"uempl"],
    "marital_status": [r"marital", r"married", r"marsta"],
    "trust": [r"trust", r"ppltrst"],
    "safety": [r"safety", r"safe"],
    "social_meetings": [r"social", r"meet"],
    "age": [r"^age$", r" age ", r"yrbrn"],
    "gender": [r"gender", r"sex"],
}


def normalize_label(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(text).lower()).strip()


def detect_person_level_file() -> tuple[str | None, Path | None]:
    for source_name, path in PERSON_FILE_CANDIDATES:
        if path.exists():
            return source_name, path
    return None, None


def detect_columns(columns: list[str]) -> dict[str, str]:
    normalized = {column: normalize_label(column) for column in columns}
    detected: dict[str, str] = {}
    for target, patterns in PATTERN_MAP.items():
        for column, normalized_name in normalized.items():
            if any(re.search(pattern, normalized_name) for pattern in patterns):
                detected[target] = column
                break
    return detected


def main() -> None:
    ensure_project_dirs()

    country_path = PROCESSED_DIR / "country_single_year.csv"
    if not country_path.exists():
        raise FileNotFoundError(
            "Сначала подготовьте основной single-year dataset: python src/download_data.py && python src/prepare_data.py"
        )

    country = pd.read_csv(country_path).copy()
    country["life_satisfaction"] = country["happiness_score"]
    country["income_ppp"] = country["gdp_per_capita_ppp"]
    country["log_income"] = country["log_gdp_per_capita"].fillna(
        np.log(country["income_ppp"].where(country["income_ppp"] > 0))
    )
    country["financial_stress_proxy"] = country["wb_unemployment_rate"]
    country["freedom_control_proxy"] = country["whr_freedom_contribution"]
    country["health_proxy"] = country["wb_life_expectancy"].fillna(country["whr_healthy_life_contribution"])
    country["social_support_proxy"] = country["whr_social_support_contribution"]
    country["safety_proxy"] = np.nan
    country["employment_proxy"] = country["wb_unemployment_rate"]
    country["income_group_4"] = pd.qcut(
        country["income_ppp"],
        q=4,
        labels=["Низкий доход", "Ниже среднего", "Выше среднего", "Высокий доход"],
        duplicates="drop",
    )

    country_out = country[
        [
            "country",
            "code",
            "year",
            "world_region",
            "life_satisfaction",
            "income_ppp",
            "log_income",
            "income_group_4",
            "financial_stress_proxy",
            "freedom_control_proxy",
            "health_proxy",
            "social_support_proxy",
            "employment_proxy",
            "wb_inflation",
        ]
    ].copy()
    country_out.to_csv(PROCESSED_DIR / "mechanisms_country.csv", index=False)

    source_name, person_path = detect_person_level_file()
    summary: dict[str, object] = {
        "country_rows": int(len(country_out)),
        "person_level_source": source_name,
        "person_level_path": str(person_path.relative_to(person_path.parents[1])) if person_path else None,
        "person_level_prepared": False,
        "detected_columns": {},
    }

    if person_path is None:
        save_json(REPORTS_DIR / "mechanisms_prepare_summary.json", summary)
        print("Prepared mechanisms_country.csv. No person-level file detected.")
        return

    person_raw = pd.read_csv(person_path, low_memory=False)
    detected = detect_columns(person_raw.columns.tolist())
    summary["detected_columns"] = detected

    if not detected:
        save_json(REPORTS_DIR / "mechanisms_prepare_summary.json", summary)
        print("Prepared mechanisms_country.csv. Person-level file found but no likely columns were detected.")
        return

    prepared = pd.DataFrame(index=person_raw.index)
    for target, source_col in detected.items():
        prepared[target] = person_raw[source_col]

    prepared["source_dataset"] = source_name
    prepared = prepared.dropna(how="all", subset=[col for col in prepared.columns if col != "source_dataset"]).copy()
    prepared.to_csv(PROCESSED_DIR / "mechanisms_person_level.csv", index=False)
    summary["person_level_prepared"] = True
    summary["person_level_rows"] = int(len(prepared))

    save_json(REPORTS_DIR / "mechanisms_prepare_summary.json", summary)
    print(f"Prepared mechanisms_country.csv and mechanisms_person_level.csv from {source_name}.")


if __name__ == "__main__":
    main()
