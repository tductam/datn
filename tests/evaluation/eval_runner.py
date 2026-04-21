"""Simple evaluation runner scaffold for the research agent project."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def _load_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def run_component_eval(component: str) -> dict:
    benchmark_questions = _load_json(ROOT / "benchmark_questions.json")
    contradiction_benchmark = _load_json(ROOT / "contradiction_benchmark.json")

    return {
        "component": component,
        "benchmark_questions": len(benchmark_questions),
        "contradiction_cases": len(contradiction_benchmark),
        "note": "This scaffold validates benchmark inputs. Integrate live model scoring next.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run evaluation scaffolding for research agent")
    parser.add_argument("--all", action="store_true", help="Run all component evaluations")
    parser.add_argument("--component", type=str, default="all", help="Component name to evaluate")
    args = parser.parse_args()

    component = "all" if args.all else args.component
    result = run_component_eval(component)

    output_path = ROOT / "evaluation_results.json"
    output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    print(json.dumps(result, indent=2))
    print(f"Saved results to {output_path}")


if __name__ == "__main__":
    main()
