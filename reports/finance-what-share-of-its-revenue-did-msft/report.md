# What share of its revenue did MSFT spend on research and development in its last two fiscal years?

In fiscal 2026 (ended June 30, 2026), Microsoft spent $35,562 million on research and development against revenue of $331,839 million, or about 10.7% of revenue. In fiscal 2025 (ended June 30, 2025), R&D expense was $32,488 million on revenue of $281,724 million, or about 11.5%.

## Evidence

- MSFT research and development expense for fiscal 2026 (2025-07-01 to 2026-06-30) was $35,562 million. ("MSFT ResearchAndDevelopmentExpense from 2025-07-01 to 2026-06-30: 35562000000 USD (form 10-K, filed 2026-07-29)") [source](https://data.sec.gov/api/xbrl/companyconcept/CIK0000789019/us-gaap/ResearchAndDevelopmentExpense.json)
- MSFT revenue for fiscal 2026 (2025-07-01 to 2026-06-30) was $331,839 million. ("MSFT RevenueFromContractWithCustomerExcludingAssessedTax from 2025-07-01 to 2026-06-30: 331839000000 USD (form 10-K, filed 2026-07-29)") [source](https://data.sec.gov/api/xbrl/companyconcept/CIK0000789019/us-gaap/RevenueFromContractWithCustomerExcludingAssessedTax.json)
- MSFT research and development expense for fiscal 2025 (2024-07-01 to 2025-06-30) was $32,488 million. ("MSFT ResearchAndDevelopmentExpense from 2024-07-01 to 2025-06-30: 32488000000 USD (form 10-K, filed 2026-07-29)") [source](https://data.sec.gov/api/xbrl/companyconcept/CIK0000789019/us-gaap/ResearchAndDevelopmentExpense.json)
- MSFT revenue for fiscal 2025 (2024-07-01 to 2025-06-30) was $281,724 million. ("MSFT RevenueFromContractWithCustomerExcludingAssessedTax from 2024-07-01 to 2025-06-30: 281724000000 USD (form 10-K, filed 2026-07-29)") [source](https://data.sec.gov/api/xbrl/companyconcept/CIK0000789019/us-gaap/RevenueFromContractWithCustomerExcludingAssessedTax.json)

## Calculations

```python
print("FY2026:", 35562/331839*100)
print("FY2025:", 32488/281724*100)
```

It printed: `FY2026: 10.716642709265638
FY2025: 11.531853871164687`

## Checks

- 4 claims have an exact quote, checked by code. 0 were removed because their quote was not in the source.
- This informs about filings. It is not advice to invest.

## Setup and cost

- task: finance, model: deepseek, search: parallel, coder: loop, checker: hidden_tests, send_back: 2, language: English, budget_usd: 0.08
- US$0.001, 12 calls to the model, 22 seconds

| Stage | US$ | Seconds |
|:--|--:|--:|
| search | 0.0009 | 22 |
