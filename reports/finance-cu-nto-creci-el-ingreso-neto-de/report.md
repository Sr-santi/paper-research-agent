# ¿Cuánto creció el ingreso neto de AMZN en su último año fiscal?

En el año fiscal cerrado el 31 de diciembre de 2025, el ingreso neto de Amazon (AMZN) fue de $77.670 millones, frente a $59.248 millones en el año fiscal 2024. El crecimiento fue de $18.422 millones, equivalente a un aumento de aproximadamente 31,1% interanual.

## Evidence

- El ingreso neto de AMZN en el año fiscal terminado el 31 de diciembre de 2025 fue de $77.670 millones. ("Equity-method investment activity, net of tax | (12) | (101) | (554) | | Net income | $ | 30,425 | $ | 59,248 | $ | 77,670") [source](https://www.sec.gov/Archives/edgar/data/1018724/000101872426000004/amzn-20251231.htm)
- El ingreso neto de AMZN en el año fiscal 2024 fue de $59.248 millones. ("Net income (loss) | $ | (2,722) | $ | 30,425 | $ | 59,248") [source](https://www.sec.gov/Archives/edgar/data/1018724/000101872425000004/amzn-20241231.htm)
- El ingreso neto aumentó $18.422 millones respecto al año fiscal anterior, un crecimiento de aproximadamente 31,1%. ("Net income | 30,425 | 59,248 | 77,670 | | Adjustments to reconcile net income to net cash from operating activities") [source](https://www.sec.gov/Archives/edgar/data/1018724/000101872426000004/amzn-20251231.htm)

## Calculations

```python
ni2025=77670; ni2024=59248
print(ni2025-ni2024, (ni2025-ni2024)/ni2024*100)
```

It printed: `18422 31.09303267620848`

## Checks

- 3 claims have an exact quote, checked by code. 0 were removed because their quote was not in the source.
- This informs about filings. It is not advice to invest.

## Setup and cost

- task: finance, model: deepseek, search: parallel, coder: loop, thinking: code, context: summary, checker: hidden_tests, send_back: 2, language: Spanish, budget_usd: 0.6
- US$0.001, 7 calls to the model, 3 seconds

| Stage | US$ | Seconds |
|:--|--:|--:|
| search | 0.0009 | 2 |
