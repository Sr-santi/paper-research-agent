# How did the operating margin of AAPL change in its last two fiscal years?

Apple's operating margin rose from about 31.5% in fiscal 2024 (operating income $123.216B on revenue $391.035B) to about 32.0% in fiscal 2025 (operating income $133.050B on revenue $416.161B), and then to about 33.0% in fiscal 2026 (operating income $158.063B on revenue $478.834B) — an increase of roughly 1.5 percentage points over the two years, with fiscal 2026 up about 1.0 point from fiscal 2025.

## Evidence

- Apple's operating income for fiscal 2024 (2023-10-01 to 2024-09-28) was $123.216 billion. ("AAPL OperatingIncomeLoss from 2023-10-01 to 2024-09-28: 123216000000 USD (form 10-K, filed 2026-11-03)") [source](https://data.sec.gov/api/xbrl/companyconcept/CIK0000320193/us-gaap/OperatingIncomeLoss.json)
- Apple's revenue for fiscal 2024 (2023-10-01 to 2024-09-28) was $391.035 billion. ("AAPL RevenueFromContractWithCustomerExcludingAssessedTax from 2023-10-01 to 2024-09-28: 391035000000 USD (form 10-K, filed 2026-11-03)") [source](https://data.sec.gov/api/xbrl/companyconcept/CIK0000320193/us-gaap/RevenueFromContractWithCustomerExcludingAssessedTax.json)
- Apple's operating income for fiscal 2025 (2024-09-29 to 2025-09-27) was $133.050 billion. ("AAPL OperatingIncomeLoss from 2024-09-29 to 2025-09-27: 133050000000 USD (form 10-K, filed 2026-11-03)") [source](https://data.sec.gov/api/xbrl/companyconcept/CIK0000320193/us-gaap/OperatingIncomeLoss.json)
- Apple's revenue for fiscal 2025 (2024-09-29 to 2025-09-27) was $416.161 billion. ("AAPL RevenueFromContractWithCustomerExcludingAssessedTax from 2024-09-29 to 2025-09-27: 416161000000 USD (form 10-K, filed 2026-11-03)") [source](https://data.sec.gov/api/xbrl/companyconcept/CIK0000320193/us-gaap/RevenueFromContractWithCustomerExcludingAssessedTax.json)
- Apple's operating income for fiscal 2026 (2025-09-28 to 2026-09-26) was $158.063 billion. ("AAPL OperatingIncomeLoss from 2025-09-28 to 2026-09-26: 158063000000 USD (form 10-K, filed 2026-11-03)") [source](https://data.sec.gov/api/xbrl/companyconcept/CIK0000320193/us-gaap/OperatingIncomeLoss.json)
- Apple's revenue for fiscal 2026 (2025-09-28 to 2026-09-26) was $478.834 billion. ("AAPL RevenueFromContractWithCustomerExcludingAssessedTax from 2025-09-28 to 2026-09-26: 478834000000 USD (form 10-K, filed 2026-11-03)") [source](https://data.sec.gov/api/xbrl/companyconcept/CIK0000320193/us-gaap/RevenueFromContractWithCustomerExcludingAssessedTax.json)

## Calculations

```python
oi24=123216000000; rev24=391035000000
oi25=133050000000; rev25=416161000000
oi26=158063000000; rev26=478834000000
m24=oi24/rev24*100; m25=oi25/rev25*100; m26=oi26/rev26*100
print(m24, m25, m26)
print("25 vs 24 chg", m25-m24)
print("26 vs 25 chg", m26-m25)
```

It printed: `31.510222870075566 31.970799762591884 33.00997840587761
25 vs 24 chg 0.4605768925163183
26 vs 25 chg 1.0391786432857266`

```python
print(33.00997840587761-31.510222870075566)
```

It printed: `1.499755535802045`

## Checks

- 6 claims have an exact quote, checked by code. 0 were removed because their quote was not in the source.
- This informs about filings. It is not advice to invest.

## Setup and cost

- task: finance, model: deepseek, search: parallel, coder: loop, checker: hidden_tests, send_back: 2, language: English, budget_usd: 0.6
- US$0.001, 4 calls to the model, 1 seconds

| Stage | US$ | Seconds |
|:--|--:|--:|
| search | 0.0006 | 0 |
