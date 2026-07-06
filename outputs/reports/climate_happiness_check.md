# Climate and happiness check

Dataset: strict single-year sample for 2024.

- Countries in climate check: 133.
- Climate proxy: mean annual surface temperature averaged over 1991-2020.
- Pearson(temp, happiness): -0.511 (p=3.228e-10)
- Spearman(temp, happiness): -0.478 (p=6.178e-09)
- Climate-only model R^2: 0.261
- Climate + log GDP model R^2: 0.648
- Climate coefficient after income control: -0.015 (p=0.08256)
- Quadratic climate term p-value: 0.0436

## What this means

- После контроля дохода отдельный вклад средней температуры уже не выглядит статистически устойчивым.
- Квадратичный член намекает, что связь может быть нелинейной.
- Climate should be treated as context, not as a clean causal driver here: richer countries are often cooler on average, so climate and development are partly entangled.

## Temperature quartiles

| Group | Countries | Mean temp °C | Mean happiness | Median GDP PPP |
|---|---:|---:|---:|---:|
| Coolest quartile | 34 | 6.79 | 6.524 | 47,565 |
| Cool-mid quartile | 33 | 15.48 | 5.682 | 22,072 |
| Warm-mid quartile | 33 | 23.28 | 5.128 | 12,584 |
| Warmest quartile | 33 | 26.63 | 5.155 | 7,662 |

## Coldest countries in the 135-country sample

- Canada: -3.70 °C, happiness 6.803
- Tajikistan: -0.09 °C, happiness 5.411
- Kyrgyzstan: 0.43 °C, happiness 5.858
- Norway: 0.86 °C, happiness 7.262
- Mongolia: 1.44 °C, happiness 5.833

## Warmest countries in the 135-country sample

- Senegal: 28.74 °C, happiness 4.856
- Mali: 28.68 °C, happiness 4.345
- Burkina Faso: 28.64 °C, happiness 4.383
- United Arab Emirates: 28.04 °C, happiness 6.759
- Oman: 27.88 °C, happiness 6.197

## Safe wording for the video

- В этих данных самые теплые страны в среднем часто счастливее не выглядят.
- Но климат здесь нельзя отделить от дохода, институтов, региона и истории развития.
- Поэтому по этому тесту климат скорее фон, чем главный объяснитель счастья.

