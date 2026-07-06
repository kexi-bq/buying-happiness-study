from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
REPORTS_DIR = PROJECT_ROOT / "outputs" / "reports"

OECD_CODES = {
    "AUS", "AUT", "BEL", "CAN", "CHL", "COL", "CRI", "CZE", "DNK", "EST", "FIN",
    "FRA", "DEU", "GRC", "HUN", "ISL", "IRL", "ISR", "ITA", "JPN", "KOR", "LVA",
    "LTU", "LUX", "MEX", "NLD", "NZL", "NOR", "POL", "PRT", "SVK", "SVN", "ESP",
    "SWE", "CHE", "TUR", "GBR", "USA",
}

AMERICA_REGIONS = {"North America", "South America"}


NAME_FIXES = {
    "bosnia and herzegovina": "bosnia and herzegovina",
    "czechia": "czechia",
    "eswatini": "eswatini",
    "hong kong sar of china": "hong kong",
    "hong kong s a r of china": "hong kong",
    "ivory coast": "cote d ivoire",
    "kyrgyzstan": "kyrgyzstan",
    "laos": "lao pdr",
    "north cyprus": "northern cyprus",
    "northern cyprus": "northern cyprus",
    "palestinian territories": "palestine",
    "state of palestine": "palestine",
    "slovakia": "slovakia",
    "somaliland region": "somaliland region",
    "taiwan province of china": "taiwan",
    "turkiye": "turkey",
    "turkiye republic of": "turkey",
    "united states": "united states",
    "vietnam": "vietnam",
    "yemen": "yemen",
    "congo brazzaville": "republic of congo",
    "congo kinshasa": "democratic republic of congo",
}


def ensure_project_dirs() -> None:
    for path in [RAW_DIR, PROCESSED_DIR, FIGURES_DIR, REPORTS_DIR]:
        path.mkdir(parents=True, exist_ok=True)


def normalize_country_name(name: str) -> str:
    text = str(name or "").strip().lower()
    text = text.replace("&", "and")
    text = re.sub(r"[()'.,-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return NAME_FIXES.get(text, text)


def safe_float(value: object) -> float | None:
    if value is None:
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(result):
        return None
    return result


def read_world_bank_indicator(path: Path, value_name: str) -> pd.DataFrame:
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = []
    for item in payload[1]:
        value = safe_float(item.get("value"))
        if value is None:
            continue
        country = item.get("country", {}).get("value")
        code = item.get("countryiso3code")
        year = item.get("date")
        if not country or not code or len(code) != 3:
            continue
        rows.append(
            {
                "country": country,
                "code": code,
                "year": int(year),
                value_name: value,
            }
        )
    return pd.DataFrame(rows)


def latest_by_country(df: pd.DataFrame, required_cols: list[str]) -> pd.DataFrame:
    sample = df.copy()
    for col in required_cols:
        sample = sample[sample[col].notna()]
    if sample.empty:
        return sample
    sample = sample.sort_values(["code", "year"])
    return sample.groupby("code", as_index=False).tail(1).reset_index(drop=True)


def save_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def zscore(series: pd.Series) -> pd.Series:
    std = series.std(ddof=0)
    if std == 0 or np.isnan(std):
        return pd.Series(np.nan, index=series.index)
    return (series - series.mean()) / std
