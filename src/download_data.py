from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from datetime import date
from pathlib import Path
from typing import Any

import requests


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
REPORTS_DIR = PROJECT_ROOT / "outputs" / "reports"
TODAY = date.today().isoformat()
USER_AGENT = "money-happiness-research/1.0"


@dataclass
class SourceRecord:
    dataset_id: str
    name: str
    level: str
    status: str
    url: str
    local_path: str
    downloaded_at: str
    description: str
    notes: str = ""


def ensure_dirs() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def download_file(url: str, destination: Path, timeout: int = 60) -> tuple[bool, str]:
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        with requests.get(
            url,
            headers={"User-Agent": USER_AGENT},
            timeout=timeout,
            stream=True,
        ) as response:
            response.raise_for_status()
            with destination.open("wb") as handle:
                for chunk in response.iter_content(chunk_size=1024 * 256):
                    if chunk:
                        handle.write(chunk)
        return True, ""
    except Exception as exc:  # noqa: BLE001
        if destination.exists():
            destination.unlink()
        return False, str(exc)


def fetch_world_bank_indicator(indicator: str, destination: Path) -> tuple[bool, str]:
    url = (
        f"https://api.worldbank.org/v2/country/all/indicator/{indicator}"
        "?format=json&per_page=20000"
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        response = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=90)
        response.raise_for_status()
        payload = response.json()
        destination.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return True, url
    except Exception as exc:  # noqa: BLE001
        if destination.exists():
            destination.unlink()
        return False, f"{url} | {exc}"


def write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def write_data_sources(records: list[SourceRecord], manual_sources: list[dict[str, str]]) -> None:
    lines = [
        "# Data Sources",
        "",
        f"Generated: {TODAY}",
        "",
        "## Automatic downloads",
        "",
        "| dataset_id | name | level | status | local_path | url | notes |",
        "|---|---|---|---|---|---|---|",
    ]
    for record in records:
        lines.append(
            "| {dataset_id} | {name} | {level} | {status} | {local_path} | {url} | {notes} |".format(
                dataset_id=record.dataset_id,
                name=record.name.replace("|", "/"),
                level=record.level,
                status=record.status,
                local_path=record.local_path,
                url=record.url,
                notes=(record.notes or "").replace("|", "/"),
            )
        )

    lines.extend(
        [
            "",
            "## Manual / fallback sources",
            "",
            "These are official sources checked for relevance. If automatic download is unavailable or unstable, use these links manually.",
            "",
        ]
    )
    for item in manual_sources:
        lines.extend(
            [
                f"### {item['name']}",
                "",
                f"- Level: {item['level']}",
                f"- URL: {item['url']}",
                f"- Why it matters: {item['why']}",
                f"- Manual instruction: {item['instruction']}",
                "",
            ]
        )

    (REPORTS_DIR / "data_sources.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ensure_dirs()

    download_jobs = [
        {
            "dataset_id": "whr_figure_2_1",
            "name": "World Happiness Report Data for Figure 2.1",
            "level": "country",
            "url": "https://files.worldhappiness.report/WHR25_Data_Figure_2.1.xlsx",
            "local_path": RAW_DIR / "whr_figure_2_1.xlsx",
            "description": "World Happiness Report figure dataset with Life Ladder and decomposed explanatory factors.",
        },
        {
            "dataset_id": "owid_happiness_cantril",
            "name": "Our World in Data Cantril ladder",
            "level": "country",
            "url": "https://ourworldindata.org/grapher/happiness-cantril-ladder.csv?v=1&csvType=full&useColumnShortNames=false",
            "local_path": RAW_DIR / "owid_happiness_cantril.csv",
            "description": "Self-reported life satisfaction series processed by Our World in Data.",
        },
        {
            "dataset_id": "owid_gdp_vs_happiness",
            "name": "Our World in Data GDP vs happiness",
            "level": "country",
            "url": "https://ourworldindata.org/grapher/gdp-vs-happiness.csv?v=1&csvType=full&useColumnShortNames=false",
            "local_path": RAW_DIR / "owid_gdp_vs_happiness.csv",
            "description": "Combined country-level series for GDP per capita PPP and life satisfaction.",
        },
        {
            "dataset_id": "owid_gini",
            "name": "Our World in Data Gini coefficient",
            "level": "country",
            "url": "https://ourworldindata.org/grapher/economic-inequality-gini-index.csv?v=1&csvType=full&useColumnShortNames=false",
            "local_path": RAW_DIR / "owid_gini.csv",
            "description": "Income inequality data for optional context on happiness and inequality.",
        },
        {
            "dataset_id": "wvs_happiness_share",
            "name": "Our World in Data share of people who say they are happy",
            "level": "individual_aggregate",
            "url": "https://ourworldindata.org/grapher/share-of-people-who-say-they-are-happy.csv?v=1&csvType=full&useColumnShortNames=false",
            "local_path": RAW_DIR / "owid_share_happy.csv",
            "description": "Values-survey aggregate happiness series as a lightweight proxy when microdata are unavailable.",
        },
        {
            "dataset_id": "owid_avg_surface_temp",
            "name": "Our World in Data average annual surface temperature",
            "level": "country",
            "url": "https://ourworldindata.org/grapher/average-annual-surface-temperature.csv?v=1&csvType=full&useColumnShortNames=false",
            "local_path": RAW_DIR / "owid_avg_surface_temp.csv",
            "description": "Country-level annual average surface temperature from ERA5 via Our World in Data, used to build a climate proxy.",
        },
    ]

    world_bank_jobs = [
        (
            "wb_gdp_ppp_constant",
            "World Bank GDP per capita PPP (constant 2021 international $)",
            "country",
            "NY.GDP.PCAP.PP.KD",
            RAW_DIR / "world_bank_gdp_ppp_constant.json",
            "GDP per capita PPP for country-level income comparisons.",
        ),
        (
            "wb_unemployment",
            "World Bank unemployment total (% of total labor force)",
            "country",
            "SL.UEM.TOTL.ZS",
            RAW_DIR / "world_bank_unemployment.json",
            "Country-level unemployment rate for multivariate analysis.",
        ),
        (
            "wb_life_expectancy",
            "World Bank life expectancy at birth, total (years)",
            "country",
            "SP.DYN.LE00.IN",
            RAW_DIR / "world_bank_life_expectancy.json",
            "Country-level health proxy.",
        ),
        (
            "wb_inflation",
            "World Bank inflation, consumer prices (annual %)",
            "country",
            "FP.CPI.TOTL.ZG",
            RAW_DIR / "world_bank_inflation.json",
            "Macro context variable, useful but optional.",
        ),
        (
            "wb_gini",
            "World Bank Gini index",
            "country",
            "SI.POV.GINI",
            RAW_DIR / "world_bank_gini.json",
            "Country-level income inequality from the World Bank API.",
        ),
    ]

    records: list[SourceRecord] = []

    for job in download_jobs:
        success, note = download_file(job["url"], job["local_path"])
        records.append(
            SourceRecord(
                dataset_id=job["dataset_id"],
                name=job["name"],
                level=job["level"],
                status="downloaded" if success else "failed",
                url=job["url"],
                local_path=str(job["local_path"].relative_to(PROJECT_ROOT)),
                downloaded_at=TODAY,
                description=job["description"],
                notes=note,
            )
        )

    for dataset_id, name, level, indicator, path, description in world_bank_jobs:
        success, note = fetch_world_bank_indicator(indicator, path)
        records.append(
            SourceRecord(
                dataset_id=dataset_id,
                name=name,
                level=level,
                status="downloaded" if success else "failed",
                url=note if success else f"https://api.worldbank.org/v2/country/all/indicator/{indicator}",
                local_path=str(path.relative_to(PROJECT_ROOT)),
                downloaded_at=TODAY,
                description=description,
                notes="" if success else note,
            )
        )

    manual_sources = [
        {
            "name": "OECD Better Life Index / Well-being Data Monitor",
            "level": "country",
            "url": "https://www.oecd.org/en/data/tools/well-being-data-monitor/better-life-index.html",
            "why": "Useful for OECD-only comparisons of income, life satisfaction, work-life balance, health, and social connections.",
            "instruction": "Open the OECD data monitor, export country-level tables for income, life satisfaction, health, social connections, and work-life balance, then save them under data/raw/ with clear filenames.",
        },
        {
            "name": "World Values Survey Wave 7 / Joint EVS-WVS 2017-2022",
            "level": "individual",
            "url": "https://www.worldvaluessurvey.org/WVSDocumentationWV7.jsp",
            "why": "Potential individual-level checks for life satisfaction, income group, employment, marital status, and health.",
            "instruction": "If microdata are needed, download the official CSV or Stata file manually and place it in data/raw/ as wvs_wave7.csv or wvs_wave7.dta. The pipeline will detect it if a CSV file is present.",
        },
        {
            "name": "European Social Survey Data Portal",
            "level": "individual",
            "url": "https://www.europeansocialsurvey.org/data-portal",
            "why": "Open-access survey with happiness, life satisfaction, health, employment, and social variables.",
            "instruction": "If you want a Europe-focused individual-level replication, manually export the relevant round and save it to data/raw/ess_microdata.*. This project currently documents ESS as a fallback source rather than hard-coding a brittle downloader.",
        },
    ]

    write_json(
        REPORTS_DIR / "download_manifest.json",
        {
            "generated_at": TODAY,
            "records": [asdict(record) for record in records],
            "manual_sources": manual_sources,
        },
    )
    write_data_sources(records, manual_sources)

    downloaded = sum(record.status == "downloaded" for record in records)
    failed = sum(record.status == "failed" for record in records)
    print(f"Download step complete. Downloaded: {downloaded}, failed: {failed}")
    print(f"Manifest: {REPORTS_DIR / 'download_manifest.json'}")


if __name__ == "__main__":
    main()
