from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .schema import AbdomenSourceCase


DEFAULT_ABDOMEN_CORE_ROOT = Path("D:/CT/abdomen_core")

MSD_LABEL_MAPS = {
    "Task03_Liver": {1: "liver", 2: "liver_tumor"},
    "Task07_Pancreas": {1: "pancreas", 2: "pancreatic_tumor"},
}

KITS23_LABEL_MAP = {
    1: "kidney",
    2: "kidney_tumor",
    3: "kidney_cyst",
}


def scan_msd_task(root: str | Path, *, source_dataset: str | None = None, primary_organ: str | None = None) -> list[AbdomenSourceCase]:
    root_path = Path(root)
    dataset_name = source_dataset or root_path.name
    label_map = MSD_LABEL_MAPS.get(root_path.name) or label_map_from_dataset_json(root_path / "dataset.json")
    inferred_organ = primary_organ or infer_primary_organ(label_map)
    image_dir = root_path / "imagesTr"
    label_dir = root_path / "labelsTr"
    cases: list[AbdomenSourceCase] = []
    for image_path in sorted(image_dir.glob("*.nii.gz")):
        if image_path.name.startswith("._"):
            continue
        label_path = label_dir / image_path.name
        if not label_path.exists():
            continue
        case_id = image_path.name.removesuffix(".nii.gz")
        cases.append(
            AbdomenSourceCase(
                case_id=f"{dataset_name}_{case_id}",
                source_dataset=dataset_name,
                ct_path=str(image_path),
                seg_path=str(label_path),
                primary_organ=inferred_organ,
                label_map=label_map,
                metadata={"adapter": "msd", "raw_case_id": case_id},
            )
        )
    return cases


def scan_kits23(root: str | Path) -> list[AbdomenSourceCase]:
    root_path = Path(root)
    cases: list[AbdomenSourceCase] = []
    for case_dir in sorted(root_path.glob("case_*")):
        image_path = case_dir / "imaging.nii.gz"
        seg_path = case_dir / "segmentation.nii.gz"
        if not image_path.exists() or not seg_path.exists():
            continue
        cases.append(
            AbdomenSourceCase(
                case_id=f"KiTS23_{case_dir.name}",
                source_dataset="KiTS23",
                ct_path=str(image_path),
                seg_path=str(seg_path),
                primary_organ="kidney",
                label_map=KITS23_LABEL_MAP,
                metadata={"adapter": "kits23", "raw_case_id": case_dir.name},
            )
        )
    return cases


def abdomen_core_paths(root: str | Path = DEFAULT_ABDOMEN_CORE_ROOT) -> dict[str, Path]:
    root_path = Path(root)
    return {
        "msd_liver": root_path / "MSD" / "Task03_Liver",
        "msd_pancreas": root_path / "MSD" / "Task07_Pancreas",
        "kits23": root_path / "KiTS23" / "kits23" / "dataset",
    }


def scan_abdomen_core(root: str | Path = DEFAULT_ABDOMEN_CORE_ROOT) -> list[AbdomenSourceCase]:
    paths = abdomen_core_paths(root)
    cases: list[AbdomenSourceCase] = []
    if paths["msd_liver"].exists():
        cases.extend(scan_msd_task(paths["msd_liver"], source_dataset="MSD_Liver", primary_organ="liver"))
    if paths["msd_pancreas"].exists():
        cases.extend(scan_msd_task(paths["msd_pancreas"], source_dataset="MSD_Pancreas", primary_organ="pancreas"))
    if paths["kits23"].exists():
        cases.extend(scan_kits23(paths["kits23"]))
    return cases


def source_case_from_row(row: dict[str, Any]) -> AbdomenSourceCase:
    raw_label_map = row.get("label_map") if isinstance(row.get("label_map"), dict) else {}
    label_map = {int(k): str(v) for k, v in raw_label_map.items()}
    return AbdomenSourceCase(
        case_id=str(row["case_id"]),
        source_dataset=str(row["source_dataset"]),
        ct_path=str(row["ct_path"]),
        seg_path=str(row["seg_path"]),
        primary_organ=str(row["primary_organ"]),
        label_map=label_map,
        image_paths=list(row.get("image_paths") or []),
        metadata=row.get("metadata") if isinstance(row.get("metadata"), dict) else {},
    )


def label_map_from_dataset_json(path: Path) -> dict[int, str]:
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    labels = data.get("labels", {})
    if isinstance(labels, dict):
        parsed: dict[int, str] = {}
        for key, value in labels.items():
            try:
                index = int(key)
            except ValueError:
                continue
            parsed[index] = normalize_label_name(str(value))
        return parsed
    return {}


def infer_primary_organ(label_map: dict[int, str]) -> str:
    joined = " ".join(label_map.values()).lower()
    for organ in ["liver", "pancreas", "kidney", "colon"]:
        if organ in joined:
            return organ
    return "abdomen"


def normalize_label_name(value: str) -> str:
    return "_".join(value.strip().lower().replace("-", " ").split())


def source_cases_to_jsonl_rows(cases: list[AbdomenSourceCase]) -> list[dict[str, Any]]:
    return [case.to_dict() for case in cases]
