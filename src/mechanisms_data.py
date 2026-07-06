from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path

from common import PROCESSED_DIR, RAW_DIR, REPORTS_DIR, ensure_project_dirs


TODAY = date.today().isoformat()


@dataclass
class MechanismSource:
    dataset_id: str
    name: str
    level: str
    status: str
    local_path: str
    url: str
    notes: str


def write_text(path: Path, lines: list[str]) -> None:
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ensure_project_dirs()

    required_country_path = PROCESSED_DIR / "country_single_year.csv"
    records: list[MechanismSource] = [
        MechanismSource(
            dataset_id="country_single_year_main",
            name="Strict 2024 country-level cross-section",
            level="country",
            status="available" if required_country_path.exists() else "missing",
            local_path=str(required_country_path.relative_to(required_country_path.parents[1])),
            url="local pipeline artifact",
            notes="Main mechanism fallback layer uses this dataset if person-level microdata are unavailable.",
        )
    ]

    manual_candidates = [
        {
            "dataset_id": "wvs_wave7_csv",
            "name": "World Values Survey Wave 7 CSV",
            "expected_filename": "wvs_wave7.csv",
            "path": RAW_DIR / "wvs_wave7.csv",
            "url": "https://www.worldvaluessurvey.org/WVSDocumentationWV7.jsp",
            "why": "Best person-level candidate for life satisfaction, happiness, income group, financial satisfaction, freedom/control, health, employment, age, gender, and trust.",
            "instruction": "Download the official Wave 7 CSV and place it in data/raw/ as wvs_wave7.csv.",
        },
        {
            "dataset_id": "ess_microdata_csv",
            "name": "European Social Survey CSV export",
            "expected_filename": "ess_microdata.csv",
            "path": RAW_DIR / "ess_microdata.csv",
            "url": "https://www.europeansocialsurvey.org/data-portal",
            "why": "Best open-access Europe-focused person-level candidate for life satisfaction, happiness, health, social meetings, safety, trust, and household income deciles.",
            "instruction": "Export the needed ESS round to CSV and place it in data/raw/ as ess_microdata.csv.",
        },
        {
            "dataset_id": "oecd_better_life_csv",
            "name": "OECD Better Life / Well-being export",
            "expected_filename": "oecd_better_life.csv",
            "path": RAW_DIR / "oecd_better_life.csv",
            "url": "https://www.oecd.org/en/data/tools/well-being-data-monitor/better-life-index.html",
            "why": "Optional country-level supplement for household income, life satisfaction, safety, social connections, health, and work-life balance.",
            "instruction": "Export the relevant OECD table to CSV and place it in data/raw/ as oecd_better_life.csv.",
        },
    ]

    for item in manual_candidates:
        records.append(
            MechanismSource(
                dataset_id=item["dataset_id"],
                name=item["name"],
                level="person" if "wvs" in item["dataset_id"] or "ess" in item["dataset_id"] else "country",
                status="available" if item["path"].exists() else "manual_required",
                local_path=str(item["path"].relative_to(item["path"].parents[1])),
                url=item["url"],
                notes=item["instruction"],
            )
        )

    lines = [
        "# Mechanisms Data Sources",
        "",
        f"Generated: {TODAY}",
        "",
        "## Automatic / already available layer",
        "",
        "| dataset_id | name | level | status | local_path | notes |",
        "|---|---|---|---|---|---|",
    ]
    for record in records:
        lines.append(
            f"| {record.dataset_id} | {record.name} | {record.level} | {record.status} | {record.local_path} | {record.notes.replace('|', '/')} |"
        )

    lines.extend(
        [
            "",
            "## Manual priority sources",
            "",
            "### World Values Survey Wave 7",
            "",
            "- Official page: https://www.worldvaluessurvey.org/WVSDocumentationWV7.jsp",
            "- Put file here: `data/raw/wvs_wave7.csv`",
            "- Why this matters: best priority source for person-level links between income, financial stress, freedom/control, and life satisfaction.",
            "",
            "### European Social Survey",
            "",
            "- Official page: https://www.europeansocialsurvey.org/data-portal",
            "- Put file here: `data/raw/ess_microdata.csv`",
            "- Why this matters: strong open-access person-level source for life satisfaction, happiness, health, trust, safety, social meetings, and income deciles.",
            "",
            "### OECD Better Life / Well-being Data Monitor",
            "",
            "- Official page: https://www.oecd.org/en/data/tools/well-being-data-monitor/better-life-index.html",
            "- Put file here: `data/raw/oecd_better_life.csv`",
            "- Why this matters: useful country-level supplement if we want stronger OECD mechanism checks.",
            "",
            "## Current strategy",
            "",
            "- If person-level files are missing, the mechanisms pipeline falls back to country-level proxies from the strict 2024 sample.",
            "- That fallback is useful for story development, but it is not a substitute for person-level causal evidence.",
            "",
        ]
    )
    write_text(REPORTS_DIR / "mechanisms_data_sources.md", lines)

    (REPORTS_DIR / "mechanisms_data_manifest.json").write_text(
        json.dumps({"generated_at": TODAY, "records": [asdict(record) for record in records]}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("Mechanisms data source map generated.")


if __name__ == "__main__":
    main()
