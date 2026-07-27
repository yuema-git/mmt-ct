from __future__ import annotations

from pathlib import Path

from mmc_ct.text_side.anatomical_regions import prepare_liver_segments, require_complete_pancreas_subregions, resolve_liver_segments


def test_missing_liver_segments_are_generated_through_configured_adapter(tmp_path: Path) -> None:
    ct_path = tmp_path / "case.nii.gz"
    ct_path.write_bytes(b"ct")
    output_dir = tmp_path / "segments"
    observed: list[list[str]] = []

    def run(command: list[str]) -> None:
        observed.append(command)
        output_dir.mkdir(parents=True, exist_ok=True)
        for index in range(1, 9):
            (output_dir / f"liver_segment_{index}.nii.gz").write_bytes(b"mask")

    resolved = prepare_liver_segments(
        ct_path=ct_path,
        segments_dir=output_dir,
        executable="TotalSegmentator",
        device="gpu",
        run=run,
    )

    assert resolved == output_dir.resolve()
    assert observed == [[
        "TotalSegmentator",
        "-i",
        str(ct_path.resolve()),
        "-o",
        str(output_dir.resolve()),
        "-ta",
        "liver_segments",
        "--device",
        "gpu",
    ]]
    assert sorted(path.name for path in resolved.glob("liver_segment_*.nii.gz")) == [
        f"liver_segment_{index}.nii.gz" for index in range(1, 9)
    ]


def test_non_liver_case_does_not_invoke_liver_segmenter(tmp_path: Path) -> None:
    ct_path = tmp_path / "pancreas.nii.gz"
    ct_path.write_bytes(b"ct")

    resolved = resolve_liver_segments(
        organ="pancreas",
        ct_path=ct_path,
        precomputed_dir=None,
        generated_dir=tmp_path / "unused",
        executable="TotalSegmentator",
        device="gpu",
        run=lambda _command: (_ for _ in ()).throw(AssertionError("must not run")),
    )

    assert resolved is None


def test_pancreas_subregions_require_head_body_and_tail(tmp_path: Path) -> None:
    for name in ("head", "body", "tail"):
        (tmp_path / f"pancreas_{name}.nii.gz").write_bytes(b"mask")

    assert require_complete_pancreas_subregions(tmp_path) == tmp_path.resolve()
