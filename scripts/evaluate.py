#!/usr/bin/env python3
# scripts/evaluate.py
"""
Run RAGAS evaluation against a golden test set.

Usage:
    python scripts/evaluate.py

Place golden test cases in scripts/golden_samples.json with this format:
[
  {
    "question": "Where does Paul work?",
    "answer": "Paul works at KrishAI.",
    "contexts": ["Paul is an ML researcher at KrishAI Technologies."],
    "ground_truth": "KrishAI Technologies"
  }
]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from rich.console import Console
from rich.table import Table

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from rag_memory.evaluation.ragas_eval import run_ragas_eval

console = Console()
GOLDEN_PATH = Path(__file__).parent / "golden_samples.json"

SAMPLE_GOLDEN = [
    {
        "question": "What programming language does the user prefer?",
        "answer": "The user prefers Python.",
        "contexts": [
            "User mentioned they prefer Python over R for ML work.",
            "User has been using Python for 5 years.",
        ],
        "ground_truth": "Python",
    },
    {
        "question": "Where does the user work?",
        "answer": "The user works at KrishAI Technologies.",
        "contexts": ["User works at KrishAI as an ML researcher."],
        "ground_truth": "KrishAI Technologies",
    },
]


def main() -> None:
    if GOLDEN_PATH.exists():
        samples = json.loads(GOLDEN_PATH.read_text())
        console.print(f"Loaded {len(samples)} samples from {GOLDEN_PATH}")
    else:
        samples = SAMPLE_GOLDEN
        console.print(
            f"[yellow]No golden_samples.json found — using {len(samples)} built-in samples[/yellow]"
        )

    console.print("[bold]Running RAGAS evaluation...[/bold]")
    scores = run_ragas_eval(samples)

    table = Table(title="RAGAS Evaluation Results", show_header=True)
    table.add_column("Metric", style="cyan")
    table.add_column("Score", style="green")

    targets = {
        "faithfulness": 0.7,
        "answer_relevancy": 0.7,
        "context_precision": 0.7,
        "context_recall": 0.7,
    }

    all_pass = True
    for metric, score in scores.items():
        target = targets.get(metric, 0.7)
        status = "✓" if score >= target else "✗"
        if score < target:
            all_pass = False
        table.add_row(metric, f"{score:.3f} {status} (target ≥ {target})")

    console.print(table)
    if not all_pass:
        console.print("[red]Some metrics below target.[/red]")
        sys.exit(1)
    console.print("[green]All metrics above target.[/green]")


if __name__ == "__main__":
    main()
