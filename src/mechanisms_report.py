from __future__ import annotations

import json

import pandas as pd

from common import REPORTS_DIR, ensure_project_dirs


def write_text(name: str, lines: list[str]) -> None:
    (REPORTS_DIR / name).write_text("\n".join(lines) + "\n", encoding="utf-8")


def fmt(value: float | int | str | None, digits: int = 2) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "n/a"
    if isinstance(value, str):
        return value
    if abs(float(value)) >= 1000:
        return f"{float(value):,.0f}"
    return f"{float(value):.{digits}f}"


def coef(results: pd.DataFrame, model: str, variable: str) -> tuple[float | None, float | None]:
    row = results[(results["model"] == model) & (results["variable"] == variable)]
    if row.empty:
        return None, None
    return float(row.iloc[0]["coefficient"]), float(row.iloc[0]["p_value"])


def main() -> None:
    ensure_project_dirs()

    prepare_summary = json.loads((REPORTS_DIR / "mechanisms_prepare_summary.json").read_text(encoding="utf-8"))
    correlations = pd.read_csv(REPORTS_DIR / "mechanisms_correlation_table.csv")
    results = pd.read_csv(REPORTS_DIR / "mechanisms_model_results.csv")
    person_summary = json.loads((REPORTS_DIR / "person_level_detection_summary.json").read_text(encoding="utf-8"))

    person_detected = bool(person_summary["person_level_detected"])
    top_factor = correlations.iloc[0]["factor"] if not correlations.empty else "n/a"

    income_to_life_coef, income_to_life_p = coef(results, "income_to_life", "log_income")
    stress_to_life_coef, stress_to_life_p = coef(results, "stress_to_life", "financial_stress_proxy")
    control_to_life_coef, control_to_life_p = coef(results, "control_to_life", "freedom_control_proxy")
    income_to_stress_coef, income_to_stress_p = coef(results, "income_to_financial_stress", "log_income")
    income_to_control_coef, income_to_control_p = coef(results, "income_to_control", "log_income")
    income_to_health_coef, income_to_health_p = coef(results, "income_to_health", "log_income")
    health_to_life_coef, health_to_life_p = coef(results, "health_to_life", "health_proxy")

    person_lines = [
        "# Person-level findings",
        "",
    ]
    if person_detected:
        person_lines.extend(
            [
                "Person-level file was detected and lightly harmonized.",
                "",
                f"- Source: {prepare_summary.get('person_level_source')}",
                f"- Prepared rows: {prepare_summary.get('person_level_rows', 'n/a')}",
                f"- Detected columns: {', '.join(sorted(prepare_summary.get('detected_columns', {}).keys())) or 'none'}",
                "",
                "Important: this is only a light harmonization layer. Raw coding still needs manual audit before strong causal claims.",
                "",
            ]
        )
    else:
        person_lines.extend(
            [
                "No person-level microdata file was detected in this run.",
                "",
                "- Current mechanism layer therefore relies on country-level proxies.",
                "- That is useful for YouTube story development, but it is not the same thing as testing mechanisms directly on individual people.",
                "- To unlock the person-level layer, put `wvs_wave7.csv` or `ess_microdata.csv` into `data/raw/` and rerun the mechanisms pipeline.",
                "",
            ]
        )
    write_text("person_level_findings.md", person_lines)

    claim_lines = [
        "# Claim Confidence: Mechanisms",
        "",
        "| Claim | Confidence 0-10 | Evidence | Limitations | Safe wording |",
        "|---|---:|---|---|---|",
        f"| Income is linked to life satisfaction at the person level | {3 if not person_detected else 6} | Person-level file {'not available' if not person_detected else 'detected, but still lightly harmonized'} | Without audited microdata this remains weak | Person-level income-to-life-satisfaction claims still need a dedicated microdata run |",
        f"| Financial stress is linked to lower life satisfaction | 6 | Country-level unemployment proxy gives coefficient {fmt(stress_to_life_coef, 3)} with p={fmt(stress_to_life_p, 3)} | Proxy = unemployment, not direct personal financial stress | In this dataset, economic insecurity looks related to lower life satisfaction, but the proxy is rough |",
        f"| Higher income is linked to lower financial stress | 3 | Income -> unemployment proxy coefficient {fmt(income_to_stress_coef, 3)} with p={fmt(income_to_stress_p, 3)} | Proxy = unemployment, and the income -> proxy link is statistically weak in this run | The direction is negative here, but this run does not support a strong claim that higher income clearly reduces financial stress |",
        f"| Sense of control is linked to higher life satisfaction | 8 | Freedom proxy coefficient {fmt(control_to_life_coef, 3)} with p={fmt(control_to_life_p, 3)} | WHR freedom contribution is not the same as a direct control-over-life survey item | Freedom/control is one of the clearest mechanisms in this proxy layer |",
        f"| Income is linked to sense of control | 7 | Income -> freedom proxy coefficient {fmt(income_to_control_coef, 3)} with p={fmt(income_to_control_p, 3)} | Country-level proxy only | Richer countries often also look like countries with more perceived freedom of choice |",
        f"| Money helps more at low incomes | 7 | Income-group slopes are strongest where baseline income is lower | Grouping is country-level quartiles, not person-level deciles | Income seems more strongly linked to wellbeing where it still closes more basic problems |",
        "| Money directly causes happiness | 1 | No mechanism test here proves direct causality | Correlation, proxy variables, omitted variables | These data do not justify a direct causal claim |",
        "| Money can 'buy' conditions for happiness | 6 | Income clearly links to life satisfaction, freedom proxy, and health proxy; unemployment proxy is much weaker | Mechanisms are indirect, mostly country-level, and uneven across proxies | Money may be linked not only to happiness itself, but also to some conditions that make life more stable and manageable |",
        "| After a basic level, the income effect weakens | 8 | Main project and grouped mechanism checks point in the same direction | Not a universal hard threshold | After basic needs are covered, extra income is usually linked to a smaller wellbeing gain |",
        "| Happiness cannot be fully explained by money alone | 9 | Full proxy model improves fit beyond income-only, and outliers remain | Still an incomplete model | Income matters, but control, health, support, and institutions still matter too |",
        "",
    ]
    write_text("claim_confidence_mechanisms.md", claim_lines)

    summary_lines = [
        "# Money Mechanisms Summary",
        "",
        "## What we tested",
        "",
        "We tested the idea that money may be linked to wellbeing not only directly, but through more concrete conditions: less economic insecurity, more control over life, better health, and easier coverage of basic needs.",
        "",
        "## What data we found",
        "",
        "- Main fallback layer: the strict country-level 2024 cross-section.",
        "- Proxy mechanisms: unemployment as a rough financial-stress proxy, WHR freedom contribution as a control/freedom proxy, and life expectancy / health proxy for health.",
        "- Manual person-level sources are documented in `mechanisms_data_sources.md`.",
        "",
        "## Did we find person-level data?",
        "",
        f"- Person-level detected: {'yes' if person_detected else 'no'}.",
        f"- Current run status: {person_summary['note']}",
        "",
        "## What we got",
        "",
        f"- Income and life satisfaction are strongly positively linked in the proxy layer: coefficient {fmt(income_to_life_coef, 3)}, p={fmt(income_to_life_p, 3)}.",
        f"- The financial-stress proxy result is weak and mixed: the sign for income -> unemployment is negative, but the coefficient {fmt(income_to_stress_coef, 3)} comes with p={fmt(income_to_stress_p, 3)}, so this link is not robust in the current run.",
        f"- The unemployment proxy itself is negatively linked to life satisfaction: coefficient {fmt(stress_to_life_coef, 3)}, p={fmt(stress_to_life_p, 3)}.",
        f"- Control / freedom of choice looks like the strongest mechanism here: coefficient {fmt(control_to_life_coef, 3)}, p={fmt(control_to_life_p, 3)}.",
        f"- Health is a mixed channel: income is linked to the health proxy (coefficient {fmt(income_to_health_coef, 3)}, p={fmt(income_to_health_p, 3)}), and health is linked to life satisfaction (coefficient {fmt(health_to_life_coef, 3)}, p={fmt(health_to_life_p, 3)}), but this channel weakens in joint models.",
        f"- Strongest proxy factor by simple correlation: {top_factor}.",
        "",
        "## Which mechanisms are most convincing",
        "",
        "- Freedom of choice / sense of control is the clearest mechanism in this proxy layer.",
        "- The low-income pattern still fits the idea that money matters more when it closes basic problems.",
        "- Health looks relevant, but not like a cleanly isolated mediator in the current setup.",
        "",
        "## Where the evidence is weak",
        "",
        "- There is no direct person-level test of financial stress -> happiness in this run.",
        "- Unemployment is only a rough country-level proxy, not a direct measure of debt stress, bill anxiety, or inability to buy essentials.",
        "- The income -> unemployment proxy link is statistically weak here, so we should not build a strong video claim around 'money removes financial stress' based on this run alone.",
        "- We still cannot cleanly separate income effects from institutions, culture, policy, or country history.",
        "",
        "## What we cannot claim",
        "",
        "- That money directly causes happiness.",
        "- That we already proved a mediation mechanism at the individual level.",
        "- That one proxy such as unemployment fully replaces direct measures of financial stress.",
        "",
        "## Can we honestly say money can 'buy happiness'?",
        "",
        "Only in a very careful form. A safer version is: money does not look like a magic happiness button, but it may be linked to conditions that make life easier to manage, especially through control over life and basic stability. The economic-insecurity part is the weakest part of that story in this run.",
        "",
        "## Safest wording for the video",
        "",
        "The data suggest that money may be linked not only to happiness itself, but also to some conditions that make life more stable: more freedom of choice, better health, and easier coverage of basic needs. But the financial-stress part of this story is much weaker here than the control-over-life part.",
        "",
        "## What to check next",
        "",
        "- A real person-level WVS or ESS run.",
        "- More direct financial-stress variables instead of unemployment alone.",
        "- More credible mediation-style tests after audited microdata harmonization.",
        "",
    ]
    write_text("money_mechanisms_summary.md", summary_lines)

    bridge_lines = [
        "# Video Bridge: Money -> Happiness",
        "",
        "## Transition from the first study",
        "",
        "First I saw that richer countries are, on average, happier. But that was the country level. Then the next question becomes: what is happening underneath? Maybe money does not buy happiness directly. Maybe it removes some of the reasons people become unhappy.",
        "",
        "## 5 hooks",
        "",
        "- Maybe money does not make us happy. Maybe it just buys fewer reasons to be miserable.",
        "- I already saw the link between money and happiness at the level of countries. But what exactly is money buying in between?",
        "- What if money does not raise happiness directly, but reduces stress, debt pressure, and helplessness?",
        "- Maybe the formula is not 'money = happiness' but 'money = fewer things that break happiness'.",
        "- I wanted to test the most tempting version of the claim: maybe you cannot buy happiness itself, but you can buy conditions for it.",
        "",
        "## 5 endings",
        "",
        "- Money does not look like a magic button for happiness, but it can buy a safer and more manageable life.",
        "- The data suggest not 'money makes people happy' but 'money may remove part of what makes life harder'.",
        "- The honest formula is less romantic: happiness is more complicated than money, but without money basic problems hit harder.",
        "- Money does not explain everything, but it often changes the background conditions in which people are trying to live well.",
        "- Maybe happiness cannot be bought directly. But less anxiety and more control over life can sometimes be bought.",
        "",
        "## 10 Shorts lines",
        "",
        "- Maybe money buys not happiness, but the absence of panic.",
        "- The less basic stress there is, the easier it is to even get close to happiness.",
        "- Income may work more like protection from misery than like a button for joy.",
        "- Poverty often damages not only comfort, but also the feeling of control over life.",
        "- More money does not always make life happier, but it often makes it less fragile.",
        "- The question is not only happiness. The question is how many daily problems money helps you stop worrying about.",
        "- Maybe the main effect of money is not pleasure, but less fear.",
        "- After a basic level, money does not disappear. It just works more weakly.",
        "- Money may not raise the ceiling of happiness, but it can raise the floor of life.",
        "- Sometimes money is not about pleasure. It is about not falling apart.",
        "",
        "## 5 everyday examples",
        "",
        "- When the refrigerator breaks, money does not create happiness directly, but it can stop a week of stress.",
        "- When you can fix your teeth immediately, that is not euphoria. It is less pain and less anxiety.",
        "- When you have rent covered, that is not celebration. It is the feeling that tomorrow will not collapse.",
        "- When you can take a taxi after a brutal day instead of spending two more hours on the road, money can buy time and energy.",
        "- When you can leave a toxic job, money may not buy joy directly, but it can buy more control over life.",
        "",
    ]
    write_text("video_bridge_money_happiness.md", bridge_lines)

    shorts_lines = [
        "# Shorts Ideas: Mechanisms",
        "",
        "1. Maybe money buys not happiness, but fewer reasons to be unhappy.",
        "2. What is more strongly linked to life satisfaction: income or the feeling of control?",
        "3. Maybe the biggest effect of money is less basic anxiety.",
        "4. Why does money seem to matter more at low incomes?",
        "5. Money does not disappear after a basic level. Its effect just gets weaker.",
        "6. Can money buy time, safety, and freedom of choice?",
        "7. Not happiness itself, but a more stable life: maybe that is what money buys best.",
        "8. Poverty often damages not just comfort, but also the feeling of control over life.",
        "9. Money is not always plus joy. Often it is minus stress.",
        "10. The most honest formula: money matters, but it does not explain happiness by itself.",
        "",
    ]
    write_text("shorts_ideas_mechanisms.md", shorts_lines)

    print("Mechanisms reports generated.")


if __name__ == "__main__":
    main()
