from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from mmc_ct.io import write_jsonl
from mmc_ct.schema_validation import validate_benchmark_rows_schema
from mmc_ct.text_side import TextBenchmarkConfig, build_split_text_benchmark
from mmc_ct.text_side.nifti_io import result_from_dict
from mmc_ct.text_side.packaging import package_benchmark_rows
from mmc_ct.text_side.qwen import TransformersQwenRewriter


def main() -> None:
    parser = argparse.ArgumentParser(description="Build image-bound clean and same-case single-field text-conflict rows from validated fact JSON files.")
    parser.add_argument("--facts-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-conflicts-per-case", type=int, default=8)
    parser.add_argument("--max-near-per-case", type=int, default=1)
    parser.add_argument("--include-near-hard-negatives", action="store_true", help="Opt into the separate cross-case donor subset; disabled by default.")
    parser.add_argument("--split-seed", default="abdomen-text-v1")
    parser.add_argument(
        "--qwen-model",
        default=os.environ.get("MMC_QWEN_TEXT_MODEL", "/data/my/models/qwen/models/Qwen--Qwen3-8B/snapshots/master"),
        help="Local Qwen instruct checkpoint used by default for every candidate report.",
    )
    parser.add_argument("--no-qwen", action="store_true", help="Disable Qwen only for deterministic debugging.")
    args = parser.parse_args()

    results = [result_from_dict(json.loads(path.read_text(encoding="utf-8"))) for path in sorted(Path(args.facts_dir).glob("*.json"))]
    missing_volumes = [result.case_id for result in results if not result.volume_path or not result.volume_sha256]
    if missing_volumes:
        raise ValueError(f"facts_missing_authoritative_volumes:{missing_volumes}")
    rewriter = None if args.no_qwen else TransformersQwenRewriter(args.qwen_model)
    rows, assignments = build_split_text_benchmark(
        results,
        TextBenchmarkConfig(
            max_conflicts_per_case=args.max_conflicts_per_case,
            max_near_per_case=args.max_near_per_case,
            include_near_hard_negatives=args.include_near_hard_negatives,
        ),
        seed=args.split_seed,
        rewriter=rewriter,
    )
    rows = package_benchmark_rows(rows, args.output)
    validate_benchmark_rows_schema(rows)
    write_jsonl(args.output, rows)
    write_jsonl(Path(args.output).with_name("split_assignments.jsonl"), [{"case_id": key, "split": value} for key, value in sorted(assignments.items())])
    print({"fact_cases": len(results), "benchmark_rows": len(rows), "output": args.output})


if __name__ == "__main__":
    main()
