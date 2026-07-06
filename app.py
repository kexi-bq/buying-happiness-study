from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import pycountry
import statsmodels.api as sm
import streamlit as st
from scipy import stats


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "country_single_year.csv"
REPORTS_DIR = PROJECT_ROOT / "outputs" / "reports"
BEST_EXAMPLES_PATH = REPORTS_DIR / "best_country_examples.md"
UI_EXPORT_PATH = REPORTS_DIR / "ui_selected_comparison.md"

FALLBACK_EXAMPLES = {
    "Эффект низких доходов": ("Togo", "Algeria"),
    "Затухание эффекта: Canada vs Ireland": ("Canada", "Ireland"),
    "Затухание эффекта: Saudi Arabia vs Singapore": ("Saudi Arabia", "Singapore"),
    "Исключение: Mozambique vs Botswana": ("Mozambique", "Botswana"),
}


st.set_page_config(
    page_title="Можно ли купить счастье?",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def inject_css() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;700;800&display=swap');
        html, body, [class*="css"]  { font-family: "Manrope", sans-serif; }
        .stApp {
            background:
                radial-gradient(circle at top left, rgba(13,110,253,0.14), transparent 28%),
                radial-gradient(circle at top right, rgba(16,185,129,0.14), transparent 24%),
                linear-gradient(180deg, #09111f 0%, #0e1729 55%, #111d33 100%);
            color: #edf2ff;
        }
        .block-container { padding-top: 1.6rem; padding-bottom: 2rem; }
        h1, h2, h3 { color: #f8fbff; letter-spacing: -0.02em; }
        .hero-card, .metric-card, .info-card, .country-card, .outlier-card {
            background: rgba(12, 22, 41, 0.72);
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-radius: 20px;
            box-shadow: 0 18px 50px rgba(3, 7, 18, 0.35);
            backdrop-filter: blur(10px);
        }
        .hero-card { padding: 1.35rem 1.4rem; margin-bottom: 1rem; }
        .metric-card { padding: 1rem 1.1rem; min-height: 130px; }
        .metric-label { color: #94a3b8; font-size: 0.92rem; text-transform: uppercase; letter-spacing: 0.08em; }
        .metric-value { font-size: 2rem; font-weight: 800; margin-top: 0.45rem; color: #f8fbff; }
        .metric-note { color: #cbd5e1; font-size: 0.92rem; margin-top: 0.4rem; line-height: 1.35; }
        .info-card, .country-card, .outlier-card { padding: 1rem 1.1rem; }
        .eyebrow { color: #7dd3fc; font-size: 0.84rem; text-transform: uppercase; letter-spacing: 0.1em; }
        .lead { color: #e2e8f0; font-size: 1.02rem; line-height: 1.55; }
        .warning { color: #fcd34d; font-weight: 700; }
        .country-name { font-size: 1.35rem; font-weight: 800; }
        .country-kv { color: #dbeafe; margin: 0.18rem 0; }
        .small-note { color: #94a3b8; font-size: 0.9rem; }
        .section-gap { margin-top: 1.4rem; }
        .short-conclusion {
            font-size: 1.15rem;
            font-weight: 700;
            line-height: 1.45;
            color: #f8fbff;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()
    required = ["country", "code", "year", "gdp_per_capita_ppp", "happiness_score"]
    missing = [col for col in required if col not in data.columns]
    if missing:
        raise ValueError(f"В country_single_year.csv не хватает обязательных колонок: {', '.join(missing)}")

    if "log_gdp_per_capita" not in data.columns:
        data["log_gdp_per_capita"] = np.log(data["gdp_per_capita_ppp"].where(data["gdp_per_capita_ppp"] > 0))
    else:
        data["log_gdp_per_capita"] = data["log_gdp_per_capita"].fillna(
            np.log(data["gdp_per_capita_ppp"].where(data["gdp_per_capita_ppp"] > 0))
        )
    return data


def iso3_to_flag(iso3: str | float | None) -> str:
    if not iso3 or not isinstance(iso3, str):
        return "🏌"
    try:
        country = pycountry.countries.get(alpha_3=iso3.upper())
        if not country or not hasattr(country, "alpha_2"):
            return "🏌"
        return "".join(chr(127397 + ord(char)) for char in country.alpha_2.upper())
    except Exception:  # noqa: BLE001
        return "🏌"


def compute_model_columns(df: pd.DataFrame) -> tuple[pd.DataFrame, sm.regression.linear_model.RegressionResultsWrapper, sm.regression.linear_model.RegressionResultsWrapper]:
    data = df.copy()
    linear_model = sm.OLS(
        data["happiness_score"],
        sm.add_constant(data[["gdp_per_capita_ppp"]]),
    ).fit()
    log_model = sm.OLS(
        data["happiness_score"],
        sm.add_constant(data[["log_gdp_per_capita"]]),
    ).fit()

    data["expected_happiness"] = log_model.predict(sm.add_constant(data[["log_gdp_per_capita"]], has_constant="add"))
    data["residual"] = data["happiness_score"] - data["expected_happiness"]
    data["abs_residual"] = data["residual"].abs()
    data["gdp_rank"] = data["gdp_per_capita_ppp"].rank(ascending=False, method="min").astype(int)
    data["happiness_rank"] = data["happiness_score"].rank(ascending=False, method="min").astype(int)
    data["flag"] = data["code"].map(iso3_to_flag)
    data["country_label"] = data["flag"] + " " + data["country"]
    return data, linear_model, log_model


@st.cache_data(show_spinner=False)
def load_dataset() -> tuple[pd.DataFrame, dict[str, float | int], pd.DataFrame]:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            "Сначала запустите pipeline: python src/download_data.py, python src/prepare_data.py, "
            "python src/analyze.py, python src/visualize.py, python src/report_notes.py"
        )

    data = normalize_columns(pd.read_csv(DATA_PATH))
    data, linear_model, log_model = compute_model_columns(data)
    pearson_r, pearson_p = stats.pearsonr(data["gdp_per_capita_ppp"], data["happiness_score"])
    spearman_r, spearman_p = stats.spearmanr(data["gdp_per_capita_ppp"], data["happiness_score"])
    year_value = int(data["year"].mode().iloc[0])

    x_grid = np.geomspace(data["gdp_per_capita_ppp"].min(), data["gdp_per_capita_ppp"].max(), 220)
    log_grid = np.log(x_grid)
    model_line = pd.DataFrame(
        {
            "gdp_per_capita_ppp": x_grid,
            "log_gdp_per_capita": log_grid,
            "predicted_happiness": log_model.predict(sm.add_constant(pd.DataFrame({"log_gdp_per_capita": log_grid}), has_constant="add")),
        }
    )

    metrics = {
        "n_countries": int(len(data)),
        "pearson_r": float(pearson_r),
        "pearson_p": float(pearson_p),
        "spearman_r": float(spearman_r),
        "spearman_p": float(spearman_p),
        "linear_r2": float(linear_model.rsquared),
        "log_r2": float(log_model.rsquared),
        "year": year_value,
        "log_slope": float(log_model.params["log_gdp_per_capita"]),
    }
    return data, metrics, model_line


def parse_best_examples() -> dict[str, tuple[str, str]]:
    examples = dict(FALLBACK_EXAMPLES)
    if not BEST_EXAMPLES_PATH.exists():
        return examples

    lines = BEST_EXAMPLES_PATH.read_text(encoding="utf-8").splitlines()
    current_title = ""
    found_countries: list[str] = []
    for line in lines:
        if line.startswith("## "):
            if current_title and len(found_countries) >= 2:
                examples[current_title] = (found_countries[0], found_countries[1])
            current_title = line.replace("## ", "").strip()
            found_countries = []
        elif line.startswith("**") and line.endswith("**"):
            country = line.strip("*").strip()
            if country and country not in found_countries:
                found_countries.append(country)
    if current_title and len(found_countries) >= 2:
        examples[current_title] = (found_countries[0], found_countries[1])
    return examples


def filter_country_labels(country_labels: list[str], query: str, current_label: str) -> list[str]:
    if not query:
        return country_labels
    filtered = [label for label in country_labels if query.lower() in label.lower()]
    if current_label not in filtered:
        filtered = [current_label] + filtered
    return filtered


def fmt_number(value: float, digits: int = 2) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "n/a"
    if abs(value) >= 1000:
        return f"{value:,.0f}"
    return f"{value:.{digits}f}"


def make_scatter(df: pd.DataFrame, model_line: pd.DataFrame, log_x: bool) -> go.Figure:
    fig = px.scatter(
        df,
        x="gdp_per_capita_ppp",
        y="happiness_score",
        hover_name="country",
        color="world_region" if "world_region" in df.columns else None,
        hover_data={
            "flag": True,
            "gdp_per_capita_ppp": ":,.0f",
            "happiness_score": ":.3f",
            "expected_happiness": ":.3f",
            "residual": ":.3f",
            "world_region": True if "world_region" in df.columns else False,
        },
        opacity=0.9,
        color_discrete_sequence=px.colors.qualitative.Bold,
    )
    fig.update_traces(
        marker={"size": 11, "line": {"width": 0.5, "color": "rgba(255,255,255,0.35)"}},
        hovertemplate=(
            "%{customdata[0]} <b>%{hovertext}</b><br>"
            "ВВП на душу по ППС: %{x:,.0f}<br>"
            "Уровень счастья: %{y:.3f}<br>"
            "Ожидаемое счастье: %{customdata[2]:.3f}<br>"
            "Отклонение от модели: %{customdata[3]:.3f}<extra></extra>"
        ),
    )
    fig.add_trace(
        go.Scatter(
            x=model_line["gdp_per_capita_ppp"],
            y=model_line["predicted_happiness"],
            mode="lines",
            name="Модель: счастье ~ log(ВВП)",
            line={"width": 3.6, "color": "#fde047"},
        )
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(255,255,255,0.03)",
        font={"color": "#e5eefc", "family": "Manrope"},
        legend={"orientation": "h", "y": 1.08, "x": 0},
        margin={"l": 20, "r": 20, "t": 30, "b": 20},
        xaxis_title="ВВП на душу по ППС",
        yaxis_title="Уровень счастья",
        height=620,
    )
    fig.update_xaxes(type="log" if log_x else "linear", gridcolor="rgba(148,163,184,0.14)")
    fig.update_yaxes(gridcolor="rgba(148,163,184,0.14)")
    return fig


def make_diminishing_chart(model_line: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=model_line["gdp_per_capita_ppp"],
            y=model_line["predicted_happiness"],
            mode="lines",
            line={"width": 4, "color": "#22c55e"},
            fill="tozeroy",
            fillcolor="rgba(34,197,94,0.14)",
            name="Предсказанное счастье",
        )
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(255,255,255,0.03)",
        font={"color": "#e5eefc", "family": "Manrope"},
        margin={"l": 20, "r": 20, "t": 20, "b": 20},
        xaxis_title="ВВП на душу по ППС",
        yaxis_title="Предсказанный уровень счастья",
        height=380,
    )
    fig.update_xaxes(type="log", gridcolor="rgba(148,163,184,0.14)")
    fig.update_yaxes(gridcolor="rgba(148,163,184,0.14)")
    return fig


def comparison_text(row_a: pd.Series, row_b: pd.Series, gdp_q75: float) -> str:
    poorer, richer = (row_a, row_b) if row_a["gdp_per_capita_ppp"] <= row_b["gdp_per_capita_ppp"] else (row_b, row_a)
    income_ratio = richer["gdp_per_capita_ppp"] / poorer["gdp_per_capita_ppp"]
    happiness_diff = abs(richer["happiness_score"] - poorer["happiness_score"])

    if poorer["happiness_score"] > richer["happiness_score"]:
        return (
            f"{poorer['country']} беднее примерно в {income_ratio:.2f} раза, но happiness там выше. "
            "Это хороший контрпример к наивной формуле, что более высокий ВВП сам все объясняет."
        )
    if poorer["gdp_per_capita_ppp"] < gdp_q75 and income_ratio > 2 and happiness_diff > 1:
        return (
            f"{richer['country']} богаче примерно в {income_ratio:.2f} раза, и happiness отличается на {happiness_diff:.3f} пункта. "
            "Этот пример хорошо показывает, что на более низких уровнях благосостояния рост ВВП на душу по ППС часто связан с заметным ростом счастья."
        )
    if poorer["gdp_per_capita_ppp"] >= gdp_q75 and income_ratio > 1.5 and happiness_diff < 0.5:
        return (
            f"{richer['country']} богаче примерно в {income_ratio:.2f} раза, но happiness отличается всего на {happiness_diff:.3f} пункта. "
            "Это удобная иллюстрация diminishing returns: на высоких уровнях дохода дополнительный рост связан с намного более слабым приростом happiness."
        )
    return (
        f"{richer['country']} богаче примерно в {income_ratio:.2f} раза, а разница по happiness составляет {happiness_diff:.3f} пункта. "
        "Этот пример лучше читать как сравнение стран, а не как доказательство причинности."
    )


def export_comparison(row_a: pd.Series, row_b: pd.Series, note: str) -> None:
    poorer, richer = (row_a, row_b) if row_a["gdp_per_capita_ppp"] <= row_b["gdp_per_capita_ppp"] else (row_b, row_a)
    lines = [
        "# Выбранное сравнение из UI",
        "",
        f"## {row_a['country']} vs {row_b['country']}",
        "",
        f"- {row_a['country']}: ВВП на душу по ППС {row_a['gdp_per_capita_ppp']:,.0f}, счастье {row_a['happiness_score']:.3f}, ожидаемое {row_a['expected_happiness']:.3f}, отклонение {row_a['residual']:.3f}",
        f"- {row_b['country']}: ВВП на душу по ППС {row_b['gdp_per_capita_ppp']:,.0f}, счастье {row_b['happiness_score']:.3f}, ожидаемое {row_b['expected_happiness']:.3f}, отклонение {row_b['residual']:.3f}",
        f"- Более бедная страна: {poorer['country']}",
        f"- Более богатая страна: {richer['country']}",
        f"- Соотношение по ВВП: {richer['gdp_per_capita_ppp'] / poorer['gdp_per_capita_ppp']:.2f}x",
        f"- Разница по счастью: {abs(row_b['happiness_score'] - row_a['happiness_score']):.3f}",
        "",
        "## Короткий вывод",
        "",
        note,
        "",
    ]
    UI_EXPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def card_html(label: str, value: str, note: str) -> str:
    return f"""
    <div class="metric-card">
      <div class="metric-label">{label}</div>
      <div class="metric-value">{value}</div>
      <div class="metric-note">{note}</div>
    </div>
    """


def show_country_card(row: pd.Series) -> None:
    st.markdown(
        f"""
        <div class="country-card">
          <div class="country-name">{row['flag']} {row['country']}</div>
          <div class="small-note">Строгий country-level срез за 2024 год</div>
          <div class="country-kv">ВВП на душу по ППС: <b>{row['gdp_per_capita_ppp']:,.0f}</b></div>
          <div class="country-kv">Уровень счастья: <b>{row['happiness_score']:.3f}</b></div>
          <div class="country-kv">Ожидаемое счастье: <b>{row['expected_happiness']:.3f}</b></div>
          <div class="country-kv">Отклонение от модели: <b>{row['residual']:+.3f}</b></div>
          <div class="country-kv">Место по ВВП: <b>#{row['gdp_rank']}</b></div>
          <div class="country-kv">Место по счастью: <b>#{row['happiness_rank']}</b></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    inject_css()

    try:
        df, metrics, model_line = load_dataset()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()
    except Exception as exc:  # noqa: BLE001
        st.error(f"Не удалось загрузить UI dataset: {exc}")
        st.stop()

    examples = parse_best_examples()
    year = metrics["year"]
    gdp_q75 = float(df["gdp_per_capita_ppp"].quantile(0.75))

    if "country_a" not in st.session_state:
        st.session_state.country_a = "Togo" if "Togo" in df["country"].values else df.iloc[0]["country"]
    if "country_b" not in st.session_state:
        st.session_state.country_b = "Algeria" if "Algeria" in df["country"].values else df.iloc[1]["country"]
    if "country_a_query" not in st.session_state:
        st.session_state.country_a_query = ""
    if "country_b_query" not in st.session_state:
        st.session_state.country_b_query = ""

    shorts_mode = st.toggle("Режим Shorts", value=False, help="Оставляет только самые полезные блоки для записи экрана в коротком формате.")

    st.markdown(
        f"""
        <div class="hero-card">
          <div class="eyebrow">Сравнение стран, а не личных зарплат</div>
          <h1>Можно ли купить счастье?</h1>
          <p class="lead">{len(df)} стран, {year} год: ВВП на душу по ППС vs уровень счастья.</p>
          <p class="lead">Это <span class="warning">country-level анализ</span>. Он сравнивает страны, а не доходы отдельных людей.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    metric_cols = st.columns(6)
    metric_payload = [
        ("Стран", str(metrics["n_countries"]), "Строгий срез одного года"),
        ("Pearson", f"{metrics['pearson_r']:.3f}", "Связь ВВП и счастья"),
        ("Spearman", f"{metrics['spearman_r']:.3f}", "Монотонная связь"),
        ("R² линейный ВВП", f"{metrics['linear_r2']:.3f}", "Обычная шкала дохода"),
        ("R² log ВВП", f"{metrics['log_r2']:.3f}", "Лучше показывает diminishing returns"),
        ("Год", str(year), "Single-year validation"),
    ]
    for col, payload in zip(metric_cols, metric_payload):
        with col:
            st.markdown(card_html(*payload), unsafe_allow_html=True)

    log_x = st.checkbox("Log scale по X", value=True, help="По умолчанию включен, потому что связь лучше видна в логарифмическом масштабе.")

    st.markdown("## Главный график")
    st.plotly_chart(make_scatter(df, model_line, log_x), use_container_width=True, config={"displaylogo": False})
    st.caption("Каждый следующий прирост ВВП на душу по ППС связан с меньшим приростом счастья. Поэтому логарифмическая модель описывает данные лучше, чем простая линейная.")

    if shorts_mode:
        st.markdown("## Быстрые примеры для ролика")
    else:
        st.markdown("## Сравнить страны")

    example_cols = st.columns(min(4, len(examples)))
    for idx, (label, pair) in enumerate(list(examples.items())[:4]):
        with example_cols[idx]:
            if st.button(label, key=f"example_{idx}", use_container_width=True):
                if pair[0] in df["country"].values and pair[1] in df["country"].values:
                    st.session_state.country_a = pair[0]
                    st.session_state.country_b = pair[1]

    country_labels = df.sort_values("country")["country_label"].tolist()
    label_to_country = dict(zip(df["country_label"], df["country"]))
    country_to_label = dict(zip(df["country"], df["country_label"]))
    current_label_a = country_to_label[st.session_state.country_a]
    current_label_b = country_to_label[st.session_state.country_b]
    filtered_labels_a = filter_country_labels(country_labels, st.session_state.country_a_query, current_label_a)
    filtered_labels_b = filter_country_labels(country_labels, st.session_state.country_b_query, current_label_b)

    compare_cols = st.columns(2)
    with compare_cols[0]:
        st.text_input(
            "Поиск страны A",
            key="country_a_query",
            placeholder="Начните вводить страну или флаг",
        )
        label_a = st.selectbox(
            "Страна A",
            options=filtered_labels_a,
            index=filtered_labels_a.index(current_label_a),
        )
        st.session_state.country_a = label_to_country[label_a]
    with compare_cols[1]:
        st.text_input(
            "Поиск страны B",
            key="country_b_query",
            placeholder="Начните вводить страну или флаг",
        )
        label_b = st.selectbox(
            "Страна B",
            options=filtered_labels_b,
            index=filtered_labels_b.index(current_label_b),
        )
        st.session_state.country_b = label_to_country[label_b]

    row_a = df.loc[df["country"] == st.session_state.country_a].iloc[0]
    row_b = df.loc[df["country"] == st.session_state.country_b].iloc[0]

    card_cols = st.columns(2)
    with card_cols[0]:
        show_country_card(row_a)
    with card_cols[1]:
        show_country_card(row_b)

    richer = row_a if row_a["gdp_per_capita_ppp"] > row_b["gdp_per_capita_ppp"] else row_b
    poorer = row_b if richer["country"] == row_a["country"] else row_a
    income_ratio = richer["gdp_per_capita_ppp"] / poorer["gdp_per_capita_ppp"]
    gdp_diff = abs(row_a["gdp_per_capita_ppp"] - row_b["gdp_per_capita_ppp"])
    happiness_diff = abs(row_a["happiness_score"] - row_b["happiness_score"])
    auto_note = comparison_text(row_a, row_b, gdp_q75)

    st.markdown(
        f"""
        <div class="info-card section-gap">
          <div class="eyebrow">Автоматический вывод</div>
          <p class="lead"><b>Разница по ВВП на душу по ППС:</b> {gdp_diff:,.0f}</p>
          <p class="lead"><b>Во сколько раз более богатая страна богаче:</b> {income_ratio:.2f}x</p>
          <p class="lead"><b>Разница по счастью:</b> {happiness_diff:.3f}</p>
          <p class="short-conclusion">{auto_note}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    export_cols = st.columns([1.2, 1.2, 2.6])
    with export_cols[0]:
        if st.button("Экспортировать сравнение", use_container_width=True):
            export_comparison(row_a, row_b, auto_note)
            st.success(f"Сохранено: {UI_EXPORT_PATH.relative_to(PROJECT_ROOT)}")
    with export_cols[1]:
        st.button("Сохранить график как PNG", disabled=True, use_container_width=True)
    with export_cols[2]:
        st.caption("Для PNG используйте browser screenshot или уже готовые изображения из outputs/figures/, например story_map.png.")

    if shorts_mode:
        st.markdown(
            f"""
            <div class="info-card section-gap">
              <div class="eyebrow">Короткий вывод для Shorts</div>
              <p class="short-conclusion">Мы сравнивали страны, а не людей. В 2024 году более высокий ВВП на душу по ППС заметно связан с более высоким уровнем счастья, но на высоких уровнях дохода этот эффект постепенно замедляется.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    st.markdown("## Почему график замедляется?")
    st.plotly_chart(make_diminishing_chart(model_line), use_container_width=True, config={"displaylogo": False})
    st.caption(
        "Это не значит, что деньги перестают быть важны. Это значит, что связь между дополнительным доходом и дополнительным happiness становится слабее."
    )

    st.markdown("## Страны-исключения")
    outlier_cols = st.columns(2)
    positive = df.sort_values("residual", ascending=False).head(10)
    negative = df.sort_values("residual").head(10)
    with outlier_cols[0]:
        st.markdown("### Счастливее, чем предсказывает доход")
        for row in positive.itertuples(index=False):
            st.markdown(
                f"""
                <div class="outlier-card">
                  <b>{row.flag} {row.country}</b><br>
                  Фактическое счастье: {row.happiness_score:.3f}<br>
                  Ожидаемое счастье: {row.expected_happiness:.3f}<br>
                  Отклонение от модели: {row.residual:+.3f}
                </div>
                """,
                unsafe_allow_html=True,
            )
    with outlier_cols[1]:
        st.markdown("### Несчастливее, чем предсказывает доход")
        for row in negative.itertuples(index=False):
            st.markdown(
                f"""
                <div class="outlier-card">
                  <b>{row.flag} {row.country}</b><br>
                  Фактическое счастье: {row.happiness_score:.3f}<br>
                  Ожидаемое счастье: {row.expected_happiness:.3f}<br>
                  Отклонение от модели: {row.residual:+.3f}
                </div>
                """,
                unsafe_allow_html=True,
            )
    st.caption("Это не доказывает причину. Это только показывает, где простая модель дохода ошибается сильнее всего.")

    st.markdown("## Все страны")
    table_cols = st.columns([1.4, 1.2, 1.2, 1.2])
    with table_cols[0]:
        search = st.text_input("Поиск по стране", placeholder="Например, Finland")
    with table_cols[1]:
        regions = sorted([region for region in df.get("world_region", pd.Series(dtype=str)).dropna().unique().tolist()])
        selected_regions = st.multiselect("Регион", options=regions)
    with table_cols[2]:
        sort_by = st.selectbox("Сортировка", ["ВВП на душу по ППС", "Уровень счастья", "Отклонение от модели"])
    with table_cols[3]:
        ascending = st.checkbox("По возрастанию", value=False)

    gdp_range = st.slider(
        "Диапазон ВВП на душу по ППС",
        min_value=float(df["gdp_per_capita_ppp"].min()),
        max_value=float(df["gdp_per_capita_ppp"].max()),
        value=(float(df["gdp_per_capita_ppp"].min()), float(df["gdp_per_capita_ppp"].max())),
        step=500.0,
    )
    happiness_range = st.slider(
        "Диапазон уровня счастья",
        min_value=float(df["happiness_score"].min()),
        max_value=float(df["happiness_score"].max()),
        value=(float(df["happiness_score"].min()), float(df["happiness_score"].max())),
        step=0.05,
    )

    filtered = df.copy()
    if search:
        filtered = filtered[filtered["country"].str.contains(re.escape(search), case=False, regex=True)]
    if selected_regions and "world_region" in filtered.columns:
        filtered = filtered[filtered["world_region"].isin(selected_regions)]
    filtered = filtered[
        filtered["gdp_per_capita_ppp"].between(gdp_range[0], gdp_range[1])
        & filtered["happiness_score"].between(happiness_range[0], happiness_range[1])
    ]
    sort_map = {
        "ВВП на душу по ППС": "gdp_per_capita_ppp",
        "Уровень счастья": "happiness_score",
        "Отклонение от модели": "residual",
    }
    filtered = filtered.sort_values(sort_map[sort_by], ascending=ascending)

    table_df = filtered[
        ["flag", "country", "gdp_per_capita_ppp", "happiness_score", "expected_happiness", "residual", "gdp_rank", "happiness_rank"]
    ].copy()
    table_df["country_display"] = table_df["flag"] + " " + table_df["country"]
    table_df = table_df[
        ["country_display", "gdp_per_capita_ppp", "happiness_score", "expected_happiness", "residual", "gdp_rank", "happiness_rank"]
    ].rename(
        columns={
            "country_display": "Страна",
            "gdp_per_capita_ppp": "ВВП на душу по ППС",
            "happiness_score": "Уровень счастья",
            "expected_happiness": "Ожидаемое счастье",
            "residual": "Отклонение от модели",
            "gdp_rank": "Место по ВВП",
            "happiness_rank": "Место по счастью",
        }
    )
    st.dataframe(
        table_df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "ВВП на душу по ППС": st.column_config.NumberColumn(format="%.0f"),
            "Уровень счастья": st.column_config.NumberColumn(format="%.3f"),
            "Ожидаемое счастье": st.column_config.NumberColumn(format="%.3f"),
            "Отклонение от модели": st.column_config.NumberColumn(format="%+.3f"),
        },
    )


if __name__ == "__main__":
    main()
