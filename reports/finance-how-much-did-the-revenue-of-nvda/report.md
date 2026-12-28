# How much did the revenue of NVDA grow in its last fiscal year, and what does its annual report say was the main reason?

NVIDIA's revenue for fiscal year 2026 (year ended January 25, 2026) was $215,938 million, up 65% from $130,497 million in fiscal year 2025 — an increase of $85,441 million. Its annual report says revenue growth in fiscal year 2026 was driven by data center compute and networking platforms for accelerated computing and AI solutions, with Blackwell architectures representing the majority of Data Center revenue.

## Evidence

- NVIDIA's revenue for fiscal year 2026 (ended January 25, 2026) was $215,938 million. ("Revenue for fiscal year 2026 was $215.9 billion, up 65% from a year ago.") [source](https://www.sec.gov/Archives/edgar/data/1045810/000104581026000021/nvda-20260125.htm)
- Fiscal year 2025 revenue was $130,497 million and the change was reported as up 65%. ("Revenue | $ | 215,938 | $ | 130,497 | Up 65%") [source](https://www.sec.gov/Archives/edgar/data/1045810/000104581026000021/nvda-20260125.htm)
- The year-over-year revenue increase was $85,441 million. ("Revenue | $ | 215,938 | $ | 130,497 | Up 65%") [source](https://www.sec.gov/Archives/edgar/data/1045810/000104581026000021/nvda-20260125.htm)
- The annual report attributes fiscal 2026 revenue growth to data center compute and networking platforms for accelerated computing and AI solutions. ("Revenue growth in fiscal year 2026 was driven by data center compute and networking platforms for accelerated computing and AI solutions.") [source](https://www.sec.gov/Archives/edgar/data/1045810/000104581026000021/nvda-20260125.htm)
- Blackwell architectures accounted for the majority of Data Center revenue. ("Our Blackwell architectures represented the majority of our Data Center revenue.") [source](https://www.sec.gov/Archives/edgar/data/1045810/000104581026000021/nvda-20260125.htm)

## Calculations

```python
a=215938000000; b=130497000000
print(a-b, (a-b)/b*100, a/b)
```

It printed: `85441000000 65.4735357900948 1.6547353579009478`

```python
print(215938-130497)
```

It printed: `85441`

## Checks

- 5 claims have an exact quote, checked by code. 0 were removed because their quote was not in the source.
- This informs about filings. It is not advice to invest.

## Setup and cost

- task: finance, model: deepseek, search: parallel, coder: loop, checker: hidden_tests, send_back: 2, language: English, budget_usd: 0.08
- US$0.001, 5 calls to the model, 11 seconds

| Stage | US$ | Seconds |
|:--|--:|--:|
| search | 0.0007 | 10 |
