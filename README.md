# Money Happiness Research

Исследовательский mini-project для YouTube-выпуска в стиле: "Меньше веры. Больше данных."

## Вопрос

Правда ли деньги делают людей счастливее?

## Что делает pipeline

1. Скачивает открытые данные из официальных источников, когда это возможно.
2. Сохраняет метаданные по источникам и инструкции для manual fallback.
3. Готовит country-level и, если получится скачать, individual-level наборы.
4. Строит базовый анализ связи счастья, дохода и других факторов.
5. Сохраняет графики и markdown-отчеты, пригодные для сценарной работы.

## Структура

```text
money_happiness_research/
  README.md
  requirements.txt
  .gitignore
  src/
    download_data.py
    prepare_data.py
    analyze.py
    visualize.py
    report_notes.py
  data/
    raw/
    processed/
  outputs/
    figures/
    reports/
    cache/
  notebooks/
    exploratory.ipynb
```

## Как запустить

```bash
python -m pip install -r requirements.txt
python src/download_data.py
python src/prepare_data.py
python src/analyze.py
python src/visualize.py
python src/report_notes.py
python src/mechanisms_data.py
python src/mechanisms_prepare.py
python src/mechanisms_analyze.py
python src/mechanisms_visualize.py
python src/mechanisms_report.py
```

## Interactive UI

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

Если команда `streamlit` не находится в Windows PATH, используйте:

```bash
python -m streamlit run app.py
```

Или просто:

```bash
run_ui.bat
```

UI показывает строгий `2024` country-level cross-section из `data/processed/country_single_year.csv`: страны, их `GDP per capita PPP`, `happiness score`, лог-модель связи, diminishing returns, сравнение двух стран, outliers и `Shorts mode` для записи экрана.

## Mechanisms Layer

```bash
python src/mechanisms_data.py
python src/mechanisms_prepare.py
python src/mechanisms_analyze.py
python src/mechanisms_visualize.py
python src/mechanisms_report.py
```

Этот слой начинает отдельную проверку идеи «можно ли докупить счастье не напрямую, а через условия»: меньше финансового стресса, больше свободы выбора, лучшее здоровье и меньше базовой экономической нестабильности. Если person-level микроданных пока нет, pipeline не ломается и честно переходит на country-level proxy-анализ.

## Ожидаемые артефакты

- `outputs/reports/data_sources.md`
- `outputs/reports/research_summary.md`
- `outputs/reports/video_angles.md`
- `outputs/reports/shorts_ideas.md`
- PNG-графики в `outputs/figures/`
- CSV-таблицы для графиков в `outputs/figures/`

## Принципы интерпретации

- Не смешивать country-level и individual-level выводы без явной пометки.
- Аккуратно отделять корреляцию от причинности.
- Предпочитать формулировки вида "связан с", а не "доказывает".
