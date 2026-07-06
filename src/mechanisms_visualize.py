from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from common import FIGURES_DIR, PROCESSED_DIR, REPORTS_DIR, ensure_project_dirs


def save_chart(fig: plt.Figure, data: pd.DataFrame, png_name: str, csv_name: str) -> None:
    fig.savefig(FIGURES_DIR / png_name, dpi=220, bbox_inches="tight")
    data.to_csv(FIGURES_DIR / csv_name, index=False)
    plt.close(fig)


def main() -> None:
    ensure_project_dirs()
    sns.set_theme(style="whitegrid")
    plt.rcParams.update(
        {
            "figure.figsize": (12, 8),
            "axes.titlesize": 19,
            "axes.labelsize": 14,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
        }
    )

    country = pd.read_csv(PROCESSED_DIR / "mechanisms_country.csv")
    group_effects = pd.read_csv(REPORTS_DIR / "mechanisms_income_group_effects.csv")
    path_df = pd.read_csv(REPORTS_DIR / "mechanisms_path_summary.csv")
    before_after = pd.read_csv(REPORTS_DIR / "mechanisms_before_after_controls.csv")

    fig, ax = plt.subplots()
    sns.regplot(
        data=country.dropna(subset=["log_income", "life_satisfaction"]),
        x="log_income",
        y="life_satisfaction",
        scatter_kws={"s": 70, "alpha": 0.75, "color": "#0f766e"},
        line_kws={"color": "#eab308", "lw": 2.6},
        ax=ax,
    )
    ax.set_title("Доход и удовлетворенность жизнью")
    ax.set_xlabel("Log ВВП на душу по ППС")
    ax.set_ylabel("Life satisfaction / happiness")
    save_chart(fig, country.dropna(subset=["log_income", "life_satisfaction"]), "mechanism_income_vs_life_satisfaction.png", "mechanism_income_vs_life_satisfaction.csv")

    fig, ax = plt.subplots()
    stress_df = country.dropna(subset=["log_income", "financial_stress_proxy"])
    sns.regplot(
        data=stress_df,
        x="log_income",
        y="financial_stress_proxy",
        scatter_kws={"s": 70, "alpha": 0.75, "color": "#1d4ed8"},
        line_kws={"color": "#ef4444", "lw": 2.6},
        ax=ax,
    )
    ax.set_title("Доход и прокси финансового стресса")
    ax.set_xlabel("Log ВВП на душу по ППС")
    ax.set_ylabel("Безработица, %")
    save_chart(fig, stress_df, "mechanism_income_vs_financial_stress.png", "mechanism_income_vs_financial_stress.csv")

    fig, ax = plt.subplots()
    stress_life_df = country.dropna(subset=["financial_stress_proxy", "life_satisfaction"])
    sns.regplot(
        data=stress_life_df,
        x="financial_stress_proxy",
        y="life_satisfaction",
        scatter_kws={"s": 70, "alpha": 0.75, "color": "#ef4444"},
        line_kws={"color": "#0f172a", "lw": 2.6},
        ax=ax,
    )
    ax.set_title("Финансовый стресс и удовлетворенность жизнью")
    ax.set_xlabel("Безработица, %")
    ax.set_ylabel("Life satisfaction / happiness")
    save_chart(fig, stress_life_df, "mechanism_financial_stress_vs_life_satisfaction.png", "mechanism_financial_stress_vs_life_satisfaction.csv")

    fig, ax = plt.subplots()
    control_df = country.dropna(subset=["freedom_control_proxy", "life_satisfaction"])
    sns.regplot(
        data=control_df,
        x="freedom_control_proxy",
        y="life_satisfaction",
        scatter_kws={"s": 70, "alpha": 0.75, "color": "#14b8a6"},
        line_kws={"color": "#f97316", "lw": 2.6},
        ax=ax,
    )
    ax.set_title("Свобода выбора и удовлетворенность жизнью")
    ax.set_xlabel("Прокси свободы выбора")
    ax.set_ylabel("Life satisfaction / happiness")
    save_chart(fig, control_df, "mechanism_control_vs_life_satisfaction.png", "mechanism_control_vs_life_satisfaction.csv")

    fig, ax = plt.subplots()
    group_plot = group_effects.sort_values("log_income_slope", ascending=True)
    sns.barplot(data=group_plot, x="log_income_slope", y="income_group_4", hue="income_group_4", legend=False, palette="crest", ax=ax)
    ax.set_title("Где доход связан со счастьем сильнее")
    ax.set_xlabel("Наклон: life satisfaction ~ log income")
    ax.set_ylabel("")
    save_chart(fig, group_plot, "mechanism_income_effect_by_group.png", "mechanism_income_effect_by_group.csv")

    fig, ax = plt.subplots(figsize=(13, 8))
    ax.axis("off")
    positions = {
        "Доход": (0.15, 0.55),
        "Финансовый стресс (прокси)": (0.48, 0.82),
        "Контроль / свобода (прокси)": (0.48, 0.55),
        "Здоровье (прокси)": (0.48, 0.28),
        "Удовлетворенность жизнью": (0.83, 0.55),
    }
    for label, (x, y) in positions.items():
        ax.text(x, y, label, ha="center", va="center", fontsize=14, fontweight="bold", bbox={"boxstyle": "round,pad=0.55", "facecolor": "#e2e8f0", "edgecolor": "#0f172a"})
    for row in path_df.itertuples(index=False):
        x1, y1 = positions[row.source]
        x2, y2 = positions[row.target]
        ax.annotate("", xy=(x2 - 0.06, y2), xytext=(x1 + 0.06, y1), arrowprops={"arrowstyle": "->", "lw": 2.2, "color": "#1d4ed8"})
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.04, f"{row.coefficient:+.2f}\np={row.p_value:.3f}", ha="center", va="center", fontsize=11, color="#0f172a")
    fig.suptitle("Упрощенная схема возможных механизмов", fontsize=20)
    save_chart(fig, path_df, "mechanism_path_diagram.png", "mechanism_path_diagram.csv")

    fig, ax = plt.subplots()
    sns.barplot(data=before_after, x="scenario", y="income_coefficient", color="#2563eb", ax=ax)
    ax.set_title("Что происходит с эффектом дохода после контролей")
    ax.set_xlabel("")
    ax.set_ylabel("Коэффициент дохода")
    ax.tick_params(axis="x", rotation=20)
    save_chart(fig, before_after, "mechanism_before_after_controls.png", "mechanism_before_after_controls.csv")

    print("Mechanisms figures saved.")


if __name__ == "__main__":
    main()
