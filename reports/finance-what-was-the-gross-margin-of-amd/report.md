# What was the gross margin of AMD in each of its last three fiscal years?

AMD's reported gross margin was 46% in fiscal 2023, 49% in fiscal 2024, and 50% in fiscal 2025. In dollar terms, gross profit was $10.46 billion on $22.68 billion of net revenue in fiscal 2023, $12.73 billion on $25.79 billion in fiscal 2024, and $17.15 billion on $34.64 billion in fiscal 2025.

## Evidence

- AMD's gross margin was 46% in fiscal 2023 and 45% in 2022. ("Gross margin as a percentage of net revenue was 46% in 2023 compared to 45% in 2022.") [source](https://www.sec.gov/Archives/edgar/data/2488/000000248824000012/amd-20231230.htm)
- AMD's fiscal 2023 gross profit was $10,460 million on net revenue of $22,680 million. ("Net revenue | $ | 22,680 | $ | 23,601 | | Cost of sales | 11,278 | 11,550 | | Amortization of acquisition-related intangibles | 942 | 1,448 | | Gross profit | 10,460") [source](https://www.sec.gov/Archives/edgar/data/2488/000000248824000012/amd-20231230.htm)
- AMD's gross margin was 50% in fiscal 2025 versus 49% in fiscal 2024. ("Gross margin of 50% increased by 1% compared to 49% in 2024") [source](https://www.sec.gov/Archives/edgar/data/2488/000000248826000018/amd-20251227.htm)
- AMD's fiscal 2025 gross profit was $17,152 million on net revenue of $34,639 million. ("Net revenue | $ | 34,639 | $ | 25,785 | | Cost of sales | 16,456 | 12,114 | | Amortization of acquisition-related intangibles | 1,031 | 946 | | Gross profit | 17,152") [source](https://www.sec.gov/Archives/edgar/data/2488/000000248826000018/amd-20251227.htm)
- AMD's fiscal 2024 gross profit was $12,725 million on net revenue of $25,785 million. ("| Gross profit | 17,152 | 12,725 | | Gross margin | 50 | % | 49 | %") [source](https://www.sec.gov/Archives/edgar/data/2488/000000248826000018/amd-20251227.htm)

## Calculations

```python
print("FY2023", 12725000000/25785000000, 25785000000-12725000000)
print("FY2024", 17152000000/34639000000)
```

It printed: `FY2023 0.49350397517936784 13060000000
FY2024 0.4951644100580271`

```python
print(10460/22680, 12725/25785, 17152/34639)
```

It printed: `0.46119929453262787 0.49350397517936784 0.4951644100580271`

## Checks

- 5 claims have an exact quote, checked by code. 0 were removed because their quote was not in the source.
- This informs about filings. It is not advice to invest.

## Setup and cost

- task: finance, model: deepseek, search: parallel, coder: loop, thinking: code, context: summary, checker: hidden_tests, send_back: 2, language: English, budget_usd: 0.6
- US$0.001, 12 calls to the model, 3 seconds

| Stage | US$ | Seconds |
|:--|--:|--:|
| search | 0.0012 | 3 |
