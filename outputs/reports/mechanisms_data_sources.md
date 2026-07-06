# Mechanisms Data Sources

Generated: 2026-07-06

## Automatic / already available layer

| dataset_id | name | level | status | local_path | notes |
|---|---|---|---|---|---|
| country_single_year_main | Strict 2024 country-level cross-section | country | available | processed\country_single_year.csv | Main mechanism fallback layer uses this dataset if person-level microdata are unavailable. |
| wvs_wave7_csv | World Values Survey Wave 7 CSV | person | manual_required | raw\wvs_wave7.csv | Download the official Wave 7 CSV and place it in data/raw/ as wvs_wave7.csv. |
| ess_microdata_csv | European Social Survey CSV export | person | manual_required | raw\ess_microdata.csv | Export the needed ESS round to CSV and place it in data/raw/ as ess_microdata.csv. |
| oecd_better_life_csv | OECD Better Life / Well-being export | country | manual_required | raw\oecd_better_life.csv | Export the relevant OECD table to CSV and place it in data/raw/ as oecd_better_life.csv. |

## Manual priority sources

### World Values Survey Wave 7

- Official page: https://www.worldvaluessurvey.org/WVSDocumentationWV7.jsp
- Put file here: `data/raw/wvs_wave7.csv`
- Why this matters: best priority source for person-level links between income, financial stress, freedom/control, and life satisfaction.

### European Social Survey

- Official page: https://www.europeansocialsurvey.org/data-portal
- Put file here: `data/raw/ess_microdata.csv`
- Why this matters: strong open-access person-level source for life satisfaction, happiness, health, trust, safety, social meetings, and income deciles.

### OECD Better Life / Well-being Data Monitor

- Official page: https://www.oecd.org/en/data/tools/well-being-data-monitor/better-life-index.html
- Put file here: `data/raw/oecd_better_life.csv`
- Why this matters: useful country-level supplement if we want stronger OECD mechanism checks.

## Current strategy

- If person-level files are missing, the mechanisms pipeline falls back to country-level proxies from the strict 2024 sample.
- That fallback is useful for story development, but it is not a substitute for person-level causal evidence.

