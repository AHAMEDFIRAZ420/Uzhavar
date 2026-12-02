# Uzhavar Ablation Evaluation Results (100 Questions)

- LLM Provider: `mock` (`gemini-1.5-flash`)
- Ragas Active: `False`

| System | Faithfulness | Citation Acc | Recall@4 | Abstention Prec | False Refusal | Clarify Acc | Warning Rate | Avg ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 77.00% | 98.46% | 100.00% | 0.00% | 0.00% | 0.00% | 0.00% | 3.55 |
| hybrid_rerank | 79.00% | 100.00% | 100.00% | 0.00% | 0.00% | 0.00% | 0.00% | 4.95 |
| grading_loop | 100.00% | 100.00% | 100.00% | 100.00% | 0.00% | 100.00% | 100.00% | 15.06 |
| groundedness_check | 80.61% | 100.00% | 100.00% | 50.00% | 0.00% | 0.00% | 100.00% | 7.71 |
| full_system | 100.00% | 100.00% | 100.00% | 100.00% | 0.00% | 100.00% | 100.00% | 25.21 |
