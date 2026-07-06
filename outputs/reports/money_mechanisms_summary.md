# Money Mechanisms Summary

## What we tested

We tested the idea that money may be linked to wellbeing not only directly, but through more concrete conditions: less economic insecurity, more control over life, better health, and easier coverage of basic needs.

## What data we found

- Main fallback layer: the strict country-level 2024 cross-section.
- Proxy mechanisms: unemployment as a rough financial-stress proxy, WHR freedom contribution as a control/freedom proxy, and life expectancy / health proxy for health.
- Manual person-level sources are documented in `mechanisms_data_sources.md`.

## Did we find person-level data?

- Person-level detected: no.
- Current run status: No person-level file was detected. Current mechanism layer therefore relies on country-level proxies.

## What we got

- Income and life satisfaction are strongly positively linked in the proxy layer: coefficient 0.776, p=0.000.
- The financial-stress proxy result is weak and mixed: the sign for income -> unemployment is negative, but the coefficient -0.294 comes with p=0.498, so this link is not robust in the current run.
- The unemployment proxy itself is negatively linked to life satisfaction: coefficient -0.040, p=0.019.
- Control / freedom of choice looks like the strongest mechanism here: coefficient 4.021, p=0.000.
- Health is a mixed channel: income is linked to the health proxy (coefficient 5.781, p=0.000), and health is linked to life satisfaction (coefficient 0.060, p=0.000), but this channel weakens in joint models.
- Strongest proxy factor by simple correlation: Доход.

## Which mechanisms are most convincing

- Freedom of choice / sense of control is the clearest mechanism in this proxy layer.
- The low-income pattern still fits the idea that money matters more when it closes basic problems.
- Health looks relevant, but not like a cleanly isolated mediator in the current setup.

## Where the evidence is weak

- There is no direct person-level test of financial stress -> happiness in this run.
- Unemployment is only a rough country-level proxy, not a direct measure of debt stress, bill anxiety, or inability to buy essentials.
- The income -> unemployment proxy link is statistically weak here, so we should not build a strong video claim around 'money removes financial stress' based on this run alone.
- We still cannot cleanly separate income effects from institutions, culture, policy, or country history.

## What we cannot claim

- That money directly causes happiness.
- That we already proved a mediation mechanism at the individual level.
- That one proxy such as unemployment fully replaces direct measures of financial stress.

## Can we honestly say money can 'buy happiness'?

Only in a very careful form. A safer version is: money does not look like a magic happiness button, but it may be linked to conditions that make life easier to manage, especially through control over life and basic stability. The economic-insecurity part is the weakest part of that story in this run.

## Safest wording for the video

The data suggest that money may be linked not only to happiness itself, but also to some conditions that make life more stable: more freedom of choice, better health, and easier coverage of basic needs. But the financial-stress part of this story is much weaker here than the control-over-life part.

## What to check next

- A real person-level WVS or ESS run.
- More direct financial-stress variables instead of unemployment alone.
- More credible mediation-style tests after audited microdata harmonization.

