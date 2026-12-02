"""
Pytest tests for Stage 7 Evaluation dataset & ablation pipeline.
"""

from collections import Counter

from app.config import Settings
from eval.run_eval import SYSTEM_NAMES, load_eval_questions, run_ablation_suite


def test_questions_jsonl_has_100_questions_and_5_buckets():
    questions = load_eval_questions()
    assert len(questions) == 100

    bucket_counts = Counter(q["bucket"] for q in questions)
    assert bucket_counts["answerable"] == 40
    assert bucket_counts["unanswerable"] == 20
    assert bucket_counts["missing_profile"] == 15
    assert bucket_counts["time_sensitive"] == 15
    assert bucket_counts["conflicting_or_stale"] == 10

    behaviors = {q["expected_behavior"] for q in questions}
    assert behaviors == {"answer", "abstain", "clarify"}


def test_ablation_suite_runs_and_full_system_outperforms_baseline(tmp_path):
    settings = Settings(LLM_PROVIDER="mock", QDRANT_IN_MEMORY=True)
    summary = run_ablation_suite(results_dir=tmp_path, settings=settings)

    assert set(summary.keys()) == set(SYSTEM_NAMES)
    assert (tmp_path / "ablation_results.json").exists()
    assert (tmp_path / "ablation_results.md").exists()

    baseline = summary["baseline"]
    full = summary["full_system"]

    assert full["total_questions"] == 100
    assert full["faithfulness"] > baseline["faithfulness"]
    assert full["abstention_precision"] >= 0.9
    assert full["false_refusal_rate"] == 0.0
    assert full["clarify_accuracy"] >= 0.9
    assert full["warning_detection_rate"] >= 0.9
