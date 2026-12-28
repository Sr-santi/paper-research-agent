# Which had the higher operating margin in its last fiscal year, KO or PEP, and by how many points?

KO had the higher operating margin in its last fiscal year (year ended December 31, 2025), at 28.7%, versus PEP's 12.2% for its fiscal year ended December 27, 2025 — a difference of about 16.5 percentage points in KO's favor.

## Evidence

- KO's consolidated operating margin was 28.7% in 2025, compared with 21.2% in 2024. ("Consolidated | 28.7 | % | 21.2 | %") [source](https://www.sec.gov/Archives/edgar/data/21344/000162828026010047/ko-20251231.htm)
- KO's operating income was $13,762 million in 2025. ("Operating income was $13,762 million in 2025, compared to $9,992 million in 2024, an increase of $3,770 million, or 38%.") [source](https://www.sec.gov/Archives/edgar/data/21344/000162828026010047/ko-20251231.htm)
- KO's net operating revenue was $47,941 million for the year ended December 31, 2025. ("KO Revenues from 2025-01-01 to 2025-12-31: 47941000000 USD (form 10-K, filed 2026-02-20)") [source](https://data.sec.gov/api/xbrl/companyconcept/CIK0000021344/us-gaap/Revenues.json)
- PEP's operating margin was 12.2% in 2025, down 1.8 points from 14.0% in 2024. ("Operating margin | 12.2 | % | 14.0 | % | (1.8)") [source](https://www.sec.gov/Archives/edgar/data/77476/000007747626000007/pep-20251227.htm)
- PEP's 2025 operating profit was $11,498 million on net revenue of $93,925 million. ("Net revenue | $ | 93,925 | $ | 91,854 | 2 | % | Operating profit | $ | 11,498 | $ | 12,887 | (11) | %") [source](https://www.sec.gov/Archives/edgar/data/77476/000007747626000007/pep-20251227.htm)

## Calculations

```python
ko = 13762/47941*100
pep = 11498/93925*100
print(ko, pep, ko-pep)
```

It printed: `28.70611793663044 12.241682193239287 16.464435743391157`

## Checks

- 5 claims have an exact quote, checked by code. 0 were removed because their quote was not in the source.
- This informs about filings. It is not advice to invest.

## Setup and cost

- task: finance, model: deepseek, search: parallel, coder: loop, checker: hidden_tests, send_back: 2, language: English, budget_usd: 0.08
- US$0.001, 8 calls to the model, 17 seconds

| Stage | US$ | Seconds |
|:--|--:|--:|
| search | 0.0010 | 16 |
