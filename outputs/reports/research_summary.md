# Research summary

## Главный вопрос

Правда ли деньги делают людей счастливее, если смотреть на данные максимально честно и не смешивать разные годы в одном главном country-level выводе?

## Какие данные использовали

- World Happiness Report / Gallup: happiness score, social support, healthy life contribution, freedom, corruption, generosity.
- Our World in Data / World Bank style macro indicators: GDP per capita PPP, life expectancy, unemployment, inflation, Gini where available.
- Главный country-level dataset теперь: строгий cross-section за 2024 год, 135 стран.
- Старый latest-available dataset сохранен как exploratory benchmark, 153 стран.

## Что получилось

- В строгом 2024 срезе связь между log GDP и happiness остается сильной: Pearson 0.799, Spearman 0.816.
- Log-модель объясняет заметно больше, чем простая линейная модель: R^2 0.638 против 0.499.
- Лучшая форма в наборе shape-моделей: LOWESS.
- Лучшая альтернативная модель: Income + support + health + freedom с adjusted R^2 0.809.
- В multivariate-модели income сохраняется, но social support сильнее: standardized 0.489 против 0.186.
- В OECD связь слабее: R^2 0.226. В Africa тоже слабее: R^2 0.143.

## Single-year validation

- Почему это надежнее: все страны в главном выводе относятся к одному и тому же году, 2024. Больше нет скрытого смешивания 2015, 2019, 2021 и 2024 в одной точке сравнения.
- Почему выбран именно 2024: среди свежих лет 2024-2023-2022 он дает наибольшее покрытие (135 стран) и при этом остается самым новым.
- Изменились ли выводы: нет, в главном смысле не изменились. Log R^2 было 0.644 в mixed-years и стало 0.638 в strict single-year.
- Что усилилось: уверенность, что глобальная связь не держалась только на артефакте старых наблюдений.
- Что ослабло: уверенность в некоторых конкретных outlier-кейсах, потому что часть стран исчезла из строгого 2024 среза.
- Проверка соседних лет тоже стабильна: R^2 в 2024 = 0.638, в 2023 = 0.634, в 2022 = 0.665.

## Что точно можно сказать

- В данных более высокий национальный доход обычно связан с более высокой удовлетворенностью жизнью.
- Эта связь лучше выглядит как log-связь, а не как простая линейная линия.
- Связь не одинаковая во всех группах стран: внутри OECD и отдельных регионов доход объясняет заметно меньше.
- Здоровье и особенно социальная поддержка могут быть не менее важны, чем доход.
- Есть устойчивые исключения: выше income-model особенно заметны Mozambique, Nicaragua, Belize, Costa Rica, Finland, ниже — Botswana, Egypt, Sri Lanka, Eswatini, Zimbabwe.

## Чего нельзя утверждать

- Что деньги автоматически и напрямую причинно делают каждого человека счастливее.
- Что существует одна универсальная зарплата или сумма, после которой счастье перестает расти.
- Что country-level график можно без потерь перенести на уровень отдельных людей.
- Что любой outlier объясняется одним фактором вроде support или health.

## Где данные ограничены

- Строгий single-year sample меньше mixed-years: 135 против 153.
- Из строгого 2024 анализа выпали 18 стран.
- Gini coverage слабое, поэтому выводы про inequality намного менее надежны.
- Это cross-section, а не causal design.
- Источники объединяют разные системы измерения, поэтому часть шума и систематической ошибки неизбежна.

## Самые сильные графики для ролика

- `01_happiness_vs_income_country.png`
- `02_log_income_vs_happiness.png`
- `03_diminishing_returns.png`
- `05_factors_comparison.png`
- `outliers.png`
- `oecd_vs_world.png`
- `07_key_takeaway_chart.png`

## Возможные хуки для YouTube

- Деньги делают счастливее. Но только если сначала починить методологию.
- Мы убрали главный statistical loophole. Вывод выжил или умер?
- После какой суммы счастье перестает расти? Возможно, это был миф не про данные, а про плохое чтение данных.
- Почему в богатых странах деньги работают слабее, чем на мировом графике?
- Что сильнее связано со счастьем: доход, здоровье или люди вокруг?

## Идеи для Shorts

- Пересобрали график только на одном году: что поменялось?
- Почему логарифм дохода честнее обычной зарплаты.
- OECD ломает простую формулу 'больше денег = больше счастья'.
- Страны счастливее, чем им 'разрешает' их экономика.
- Страны богаче, чем их уровень счастья.

## Список источников

- World Happiness Report figure data: https://files.worldhappiness.report/WHR25_Data_Figure_2.1.xlsx
- Our World in Data happiness overview: https://ourworldindata.org/happiness-and-life-satisfaction
- World Bank API: https://api.worldbank.org/

## Научные статьи про 'потолок счастья'

### Kahneman & Deaton (2010)

- Что измеряли: More than 450,000 Gallup-Healthways responses in the United States. The paper separated life evaluation from day-to-day emotional wellbeing.
- Вывод: Life evaluation kept rising with income, while emotional wellbeing improved mainly up to about $75,000 annual income.
- Где противоречие: The famous 'happiness ceiling' came from one country, one period, and one measurement approach, so it should not be universalized too fast.
- Источник: https://www.pnas.org/doi/10.1073/pnas.1011492107

### Killingsworth (2021)

- Что измеряли: Experience sampling in the United States: people repeatedly reported how they felt in real time during the day.
- Вывод: Reported wellbeing kept rising with log income above $75,000 too, with no clear plateau in the main analysis.
- Где противоречие: This directly challenged the simplified reading that money stops mattering after one fixed income number.
- Источник: https://www.pnas.org/doi/10.1073/pnas.2016976118

### Kahneman, Killingsworth, Mellers (2023)

- Что измеряли: An adversarial collaboration re-checking the disagreement between the 2010 and 2021 findings.
- Вывод: For most people, wellbeing still rises with income. For a less happy subgroup, gains flatten earlier.
- Где противоречие: The honest synthesis is not 'one side was right'. It is that the result depends on which people and which wellbeing measure you look at.
- Источник: https://www.pnas.org/doi/10.1073/pnas.2208661120

