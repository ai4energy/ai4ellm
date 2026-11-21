# ESML-Bench v0 报告

- run: `eval/esml-bench-v1/runs/sft-v4-230`
- tasks: **38**
- pass@1: **30/38 = 0.789**
- tests passed: **30/38**
- tokens: **39147**; wall: **0.6s**

## 分类

| category | pass | total | pass@1 |
|---|---:|---:|---:|
| eq-value | 11 | 14 | 0.786 |
| multi-syntax | 7 | 7 | 1.000 |
| param-value | 9 | 14 | 0.643 |
| unit-value | 3 | 3 | 1.000 |

## Hidden / visible

| split | pass | total | pass@1 |
|---|---:|---:|---:|
| visible | 25 | 31 | 0.806 |
| hidden | 5 | 7 | 0.714 |
