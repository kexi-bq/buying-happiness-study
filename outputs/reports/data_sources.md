# Data Sources

Generated: 2026-07-06

## Automatic downloads

| dataset_id | name | level | status | local_path | url | notes |
|---|---|---|---|---|---|---|
| whr_figure_2_1 | World Happiness Report Data for Figure 2.1 | country | downloaded | data\raw\whr_figure_2_1.xlsx | https://files.worldhappiness.report/WHR25_Data_Figure_2.1.xlsx |  |
| owid_happiness_cantril | Our World in Data Cantril ladder | country | downloaded | data\raw\owid_happiness_cantril.csv | https://ourworldindata.org/grapher/happiness-cantril-ladder.csv?v=1&csvType=full&useColumnShortNames=false |  |
| owid_gdp_vs_happiness | Our World in Data GDP vs happiness | country | downloaded | data\raw\owid_gdp_vs_happiness.csv | https://ourworldindata.org/grapher/gdp-vs-happiness.csv?v=1&csvType=full&useColumnShortNames=false |  |
| owid_gini | Our World in Data Gini coefficient | country | downloaded | data\raw\owid_gini.csv | https://ourworldindata.org/grapher/economic-inequality-gini-index.csv?v=1&csvType=full&useColumnShortNames=false |  |
| wvs_happiness_share | Our World in Data share of people who say they are happy | individual_aggregate | downloaded | data\raw\owid_share_happy.csv | https://ourworldindata.org/grapher/share-of-people-who-say-they-are-happy.csv?v=1&csvType=full&useColumnShortNames=false |  |
| owid_avg_surface_temp | Our World in Data average annual surface temperature | country | downloaded | data\raw\owid_avg_surface_temp.csv | https://ourworldindata.org/grapher/average-annual-surface-temperature.csv?v=1&csvType=full&useColumnShortNames=false |  |
| wb_gdp_ppp_constant | World Bank GDP per capita PPP (constant 2021 international $) | country | downloaded | data\raw\world_bank_gdp_ppp_constant.json | https://api.worldbank.org/v2/country/all/indicator/NY.GDP.PCAP.PP.KD?format=json&per_page=20000 |  |
| wb_unemployment | World Bank unemployment total (% of total labor force) | country | downloaded | data\raw\world_bank_unemployment.json | https://api.worldbank.org/v2/country/all/indicator/SL.UEM.TOTL.ZS?format=json&per_page=20000 |  |
| wb_life_expectancy | World Bank life expectancy at birth, total (years) | country | downloaded | data\raw\world_bank_life_expectancy.json | https://api.worldbank.org/v2/country/all/indicator/SP.DYN.LE00.IN?format=json&per_page=20000 |  |
| wb_inflation | World Bank inflation, consumer prices (annual %) | country | downloaded | data\raw\world_bank_inflation.json | https://api.worldbank.org/v2/country/all/indicator/FP.CPI.TOTL.ZG?format=json&per_page=20000 |  |
| wb_gini | World Bank Gini index | country | downloaded | data\raw\world_bank_gini.json | https://api.worldbank.org/v2/country/all/indicator/SI.POV.GINI?format=json&per_page=20000 |  |

## Manual / fallback sources

These are official sources checked for relevance. If automatic download is unavailable or unstable, use these links manually.

### OECD Better Life Index / Well-being Data Monitor

- Level: country
- URL: https://www.oecd.org/en/data/tools/well-being-data-monitor/better-life-index.html
- Why it matters: Useful for OECD-only comparisons of income, life satisfaction, work-life balance, health, and social connections.
- Manual instruction: Open the OECD data monitor, export country-level tables for income, life satisfaction, health, social connections, and work-life balance, then save them under data/raw/ with clear filenames.

### World Values Survey Wave 7 / Joint EVS-WVS 2017-2022

- Level: individual
- URL: https://www.worldvaluessurvey.org/WVSDocumentationWV7.jsp
- Why it matters: Potential individual-level checks for life satisfaction, income group, employment, marital status, and health.
- Manual instruction: If microdata are needed, download the official CSV or Stata file manually and place it in data/raw/ as wvs_wave7.csv or wvs_wave7.dta. The pipeline will detect it if a CSV file is present.

### European Social Survey Data Portal

- Level: individual
- URL: https://www.europeansocialsurvey.org/data-portal
- Why it matters: Open-access survey with happiness, life satisfaction, health, employment, and social variables.
- Manual instruction: If you want a Europe-focused individual-level replication, manually export the relevant round and save it to data/raw/ess_microdata.*. This project currently documents ESS as a fallback source rather than hard-coding a brittle downloader.
