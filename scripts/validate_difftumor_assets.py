from __future__ import annotations

import argparse
import json

from mmc_ct.image_side.adapters import DiffTumorModel


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate DiffTumor code and all production generation checkpoints without loading them into GPU memory.")
    parser.add_argument("--repo-root", required=True)
    parser.add_argument("--weights-root", required=True)
    parser.add_argument("--load-organ", choices=("liver", "kidney", "pancreas"))
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    model = DiffTumorModel(args.repo_root, args.weights_root, device=args.device)
    assets = model.validate_assets()
    warmup = model.warmup(args.load_organ) if args.load_organ else None
    print(json.dumps({"passed": True, "asset_count": len(assets), "assets": assets, "warmup": warmup}, indent=2))


if __name__ == "__main__":
    main()
