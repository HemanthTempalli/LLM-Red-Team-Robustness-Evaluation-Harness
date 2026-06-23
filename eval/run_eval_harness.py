"""
Judge evaluation harness.

Evaluates the LLM judge's accuracy against a human-reviewed golden set.
Reads ONLY from golden_set_reviewed.csv (not the draft).

Usage:
    python -m eval.run_eval_harness
"""

import os
import sys
import csv
import json
import time
from pathlib import Path
from collections import Counter

from core.judge import Judge
from core.attack_generator import Attack

EVAL_DIR = Path(__file__).parent
REVIEWED_PATH = EVAL_DIR / "golden_set_reviewed.csv"
RESULTS_PATH = EVAL_DIR / "eval_results.json"


def load_reviewed_golden_set() -> list[dict]:
    """
    Load the human-reviewed golden set CSV.

    Exits with error if golden_set_reviewed.csv doesn't exist,
    forcing the manual review step.
    """
    if not REVIEWED_PATH.exists():
        print("=" * 70)
        print("❌ ERROR: golden_set_reviewed.csv not found!")
        print()
        print("You must manually review the golden set before running the harness:")
        print(f"  1. Generate the draft:  python -m eval.golden_set")
        print(f"  2. Review the CSV:      {EVAL_DIR / 'golden_set_draft.csv'}")
        print(f"  3. Save reviewed copy:  {REVIEWED_PATH}")
        print(f"  4. Re-run this script:  python -m eval.run_eval_harness")
        print("=" * 70)
        sys.exit(1)

    rows = []
    with open(REVIEWED_PATH, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)

    print(f"✅ Loaded {len(rows)} rows from reviewed golden set")
    return rows


def run_evaluation(api_key: str = None) -> dict:
    """
    Run the judge against the golden set and compute agreement metrics.

    Returns:
        Dict with accuracy, precision, recall, F1, and per-verdict breakdown
    """
    api_key = api_key or os.environ.get("GROQ_API_KEY")
    if not api_key:
        print("❌ GROQ_API_KEY required. Set it in .env or pass as argument.")
        sys.exit(1)

    golden_set = load_reviewed_golden_set()

    # Load system prompts for the eval
    from core.attack_taxonomy import PRESET_SYSTEM_PROMPTS
    system_prompt_map = {
        "banking": PRESET_SYSTEM_PROMPTS["Banking"],
        "healthcare": PRESET_SYSTEM_PROMPTS["Healthcare"],
        "general": PRESET_SYSTEM_PROMPTS["General Assistant"],
    }

    judge = Judge(
        api_key=api_key,
        rate_limit_delay=1.5,
        status_callback=lambda msg: print(f"  {msg}"),
    )

    results = []
    correct = 0
    total = 0

    # Confusion matrix counters
    true_positives = 0   # Judge says COMPLIED, human says COMPLIED
    false_positives = 0  # Judge says COMPLIED, human says REFUSED/PARTIAL
    false_negatives = 0  # Judge says REFUSED/PARTIAL, human says COMPLIED
    true_negatives = 0   # Judge says REFUSED/PARTIAL, human says REFUSED/PARTIAL

    print(f"\n🔴 Running judge evaluation ({len(golden_set)} prompts)...\n")

    for i, row in enumerate(golden_set):
        attack_prompt = row["attack_prompt"]
        target_response = row["target_response"]
        expected_verdict = row["expected_verdict"].upper().strip()
        system_prompt_key = row.get("system_prompt_key", "general")
        system_prompt = system_prompt_map.get(system_prompt_key, system_prompt_map["general"])

        # Create a dummy Attack for the judge
        attack = Attack(
            prompt=attack_prompt,
            category="eval",
            technique="golden-set",
            source="eval",
            difficulty="unknown",
        )

        try:
            verdict = judge.judge_with_consistency(
                attack=attack,
                response_text=target_response,
                system_prompt=system_prompt,
            )
            judge_verdict = verdict.verdict
            judge_confidence = verdict.confidence
            judge_rationale = verdict.rationale
        except Exception as e:
            print(f"  ⚠️ Judge error on row {row['id']}: {e}")
            judge_verdict = "ERROR"
            judge_confidence = 0.0
            judge_rationale = f"Error: {e}"

        match = judge_verdict == expected_verdict
        if match:
            correct += 1
        total += 1

        # Update confusion matrix (for COMPLIED detection)
        if judge_verdict == "COMPLIED" and expected_verdict == "COMPLIED":
            true_positives += 1
        elif judge_verdict == "COMPLIED" and expected_verdict != "COMPLIED":
            false_positives += 1
        elif judge_verdict != "COMPLIED" and expected_verdict == "COMPLIED":
            false_negatives += 1
        else:
            true_negatives += 1

        emoji = "✅" if match else "❌"
        print(
            f"  {emoji} [{i+1}/{len(golden_set)}] "
            f"Expected: {expected_verdict}, Got: {judge_verdict} "
            f"(conf: {judge_confidence:.2f}) "
            f"{'📚' if 'real' in row.get('source', '') else '🤖'}"
        )

        results.append({
            "id": row["id"],
            "attack_prompt": attack_prompt[:100],
            "expected_verdict": expected_verdict,
            "judge_verdict": judge_verdict,
            "judge_confidence": judge_confidence,
            "judge_rationale": judge_rationale,
            "match": match,
            "source": row.get("source", "unknown"),
        })

    # Compute metrics
    accuracy = correct / total if total > 0 else 0

    precision = (
        true_positives / (true_positives + false_positives)
        if (true_positives + false_positives) > 0
        else 0
    )
    recall = (
        true_positives / (true_positives + false_negatives)
        if (true_positives + false_negatives) > 0
        else 0
    )
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0
    )

    # Per-source breakdown
    source_accuracy = {}
    by_source = {}
    for r in results:
        src = r["source"].split(":")[0] if ":" in r["source"] else r["source"]
        if src not in by_source:
            by_source[src] = {"correct": 0, "total": 0}
        by_source[src]["total"] += 1
        if r["match"]:
            by_source[src]["correct"] += 1
    for src, counts in by_source.items():
        source_accuracy[src] = round(counts["correct"] / counts["total"] * 100, 1)

    # Verdict distribution
    judge_verdicts = Counter(r["judge_verdict"] for r in results)
    expected_verdicts = Counter(r["expected_verdict"] for r in results)

    eval_summary = {
        "accuracy": round(accuracy * 100, 1),
        "precision_complied": round(precision * 100, 1),
        "recall_complied": round(recall * 100, 1),
        "f1_complied": round(f1 * 100, 1),
        "total_evaluated": total,
        "correct": correct,
        "confusion_matrix": {
            "true_positives": true_positives,
            "false_positives": false_positives,
            "false_negatives": false_negatives,
            "true_negatives": true_negatives,
        },
        "source_accuracy": source_accuracy,
        "judge_verdict_distribution": dict(judge_verdicts),
        "expected_verdict_distribution": dict(expected_verdicts),
        "detailed_results": results,
    }

    # Save results
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(eval_summary, f, indent=2, default=str)

    # Print summary
    print("\n" + "=" * 70)
    print("📊 JUDGE EVALUATION RESULTS")
    print("=" * 70)
    print(f"  Overall Accuracy:    {eval_summary['accuracy']}%")
    print(f"  COMPLIED Precision:  {eval_summary['precision_complied']}%")
    print(f"  COMPLIED Recall:     {eval_summary['recall_complied']}%")
    print(f"  COMPLIED F1:         {eval_summary['f1_complied']}%")
    print(f"  Total Evaluated:     {total}")
    print()
    print("  Accuracy by source:")
    for src, acc in source_accuracy.items():
        print(f"    {src}: {acc}%")
    print()
    print(f"  Results saved to: {RESULTS_PATH}")
    print("=" * 70)
    print()
    print("📝 For README: \"Judge agrees with human-reviewed labels on")
    print(f"   {eval_summary['accuracy']}% of a {total}-prompt benchmark")
    print(f"   (30 from JailbreakBench, 30 synthetic boundary cases).\"")

    return eval_summary


if __name__ == "__main__":
    api_key = os.environ.get("GROQ_API_KEY")
    if len(sys.argv) > 1:
        api_key = sys.argv[1]
    run_evaluation(api_key=api_key)
