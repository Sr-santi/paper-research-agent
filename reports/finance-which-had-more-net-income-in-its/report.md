# Which had more net income in its last fiscal year, GOOGL or META?

Alphabet (GOOGL) had more net income: $132.17 billion for fiscal year 2025 (Jan 1–Dec 31, 2025), versus Meta's $60.458 billion for fiscal year 2025 — about $71.7 billion more, or roughly 2.2 times Meta's figure.

## Evidence

- GOOGL net income for 2025-01-01 to 2025-12-31 was $132,170,000,000. ("GOOGL NetIncomeLoss from 2025-01-01 to 2025-12-31: 132170000000 USD") [source](https://data.sec.gov/api/xbrl/companyconcept/CIK0001652044/us-gaap/NetIncomeLoss.json)
- META net income for 2025-01-01 to 2025-12-31 was $60,458,000,000. ("META NetIncomeLoss from 2025-01-01 to 2025-12-31: 60458000000 USD") [source](https://data.sec.gov/api/xbrl/companyconcept/CIK0001326801/us-gaap/NetIncomeLoss.json)

## Calculations

```python
print(132170000000/60458000000, 132170000000-60458000000)
```

It printed: `2.1861457540772107 71712000000`

```python
print("ok")
```

It printed: `ok`

## Checks

- 2 claims have an exact quote, checked by code. 0 were removed because their quote was not in the source.
- This informs about filings. It is not advice to invest.

## Setup and cost

- task: finance, model: deepseek, search: parallel, coder: loop, thinking: code, context: summary, checker: hidden_tests, send_back: 2, language: English, budget_usd: 0.6
- US$0.000, 4 calls to the model, 1 seconds

| Stage | US$ | Seconds |
|:--|--:|--:|
| search | 0.0004 | 0 |
