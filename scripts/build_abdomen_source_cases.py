from __future__ import annotations

import argparse

from mmc_ct.datasets import scan_kits23, scan_msd_task, source_cases_to_jsonl_rows
from mmc_ct.io import write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description="Build abdomen CT source case JSONL from public segmentation datasets.")
    parser.add_argument("--msd-liver-root")
    parser.add_argument("--msd-pancreas-root")
    parser.add_argument("--kits23-root")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    cases = []
    if args.msd_liver_root:
        cases.extend(scan_msd_task(args.msd_liver_root, source_dataset="MSD_Liver", primary_organ="liver"))
    if args.msd_pancreas_root:
        cases.extend(scan_msd_task(args.msd_pancreas_root, source_dataset="MSD_Pancreas", primary_organ="pancreas"))
    if args.kits23_root:
        cases.extend(scan_kits23(args.kits23_root))
    write_jsonl(args.output, source_cases_to_jsonl_rows(cases))
    print({"source_cases": len(cases), "output": args.output})


if __name__ == "__main__":
    main()
