from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Callable


CommandRunner = Callable[[list[str]], None]
PANCREAS_SUBREGIONS = ("head", "body", "tail")


def resolve_liver_segments(
    *,
    organ: str,
    ct_path: str | Path,
    precomputed_dir: str | Path | None,
    generated_dir: str | Path,
    executable: str,
    device: str = "gpu",
    home_dir: str | Path | None = None,
    run: CommandRunner | None = None,
) -> Path | None:
    """Resolve anatomical subregion evidence needed by a formal case."""
    if organ.lower() != "liver":
        return None
    if precomputed_dir is not None:
        return require_complete_liver_segments(precomputed_dir)
    return prepare_liver_segments(
        ct_path=ct_path,
        segments_dir=generated_dir,
        executable=executable,
        device=device,
        home_dir=home_dir,
        run=run,
    )


def prepare_liver_segments(
    *,
    ct_path: str | Path,
    segments_dir: str | Path,
    executable: str,
    device: str = "gpu",
    home_dir: str | Path | None = None,
    run: CommandRunner | None = None,
) -> Path:
    """Return a complete S1-S8 directory, generating it when absent.

    Existing partial output is rejected instead of being combined with a new
    model run. Alignment and anatomical QC remain the responsibility of the
    NIfTI loader and fact extractor, which have access to the liver mask.
    """
    source = Path(ct_path).resolve()
    destination = Path(segments_dir).resolve()
    if not source.is_file():
        raise FileNotFoundError(f"liver_segment_ct_missing:{source}")
    if not executable.strip():
        raise ValueError("totalsegmentator_executable_missing")
    if device not in {"gpu", "cpu", "mps"} and not device.startswith("gpu:"):
        raise ValueError(f"invalid_totalsegmentator_device:{device}")

    expected = _expected_segment_paths(destination)
    existing = [path for path in expected if path.exists()]
    if len(existing) == len(expected):
        return destination
    if existing:
        missing = [path.name for path in expected if not path.exists()]
        raise ValueError(f"incomplete_existing_liver_segments:{','.join(missing)}")

    destination.mkdir(parents=True, exist_ok=True)
    command = [
        executable,
        "-i",
        str(source),
        "-o",
        str(destination),
        "-ta",
        "liver_segments",
        "--device",
        device,
    ]
    if run is not None:
        run(command)
    else:
        _run_checked(command, home_dir=home_dir)

    missing = [path.name for path in expected if not path.is_file()]
    if missing:
        raise RuntimeError(f"totalsegmentator_liver_segments_incomplete:{','.join(missing)}")
    return destination


def require_complete_liver_segments(segments_dir: str | Path) -> Path:
    destination = Path(segments_dir).resolve()
    missing = [path.name for path in _expected_segment_paths(destination) if not path.is_file()]
    if missing:
        raise ValueError(f"required_liver_segments_missing:{','.join(missing)}")
    return destination


def require_complete_pancreas_subregions(subregions_dir: str | Path) -> Path:
    destination = Path(subregions_dir).resolve()
    missing = [
        path.name
        for path in _expected_pancreas_subregion_paths(destination)
        if not path.is_file()
    ]
    if missing:
        raise ValueError(f"required_pancreas_subregions_missing:{','.join(missing)}")
    return destination


def _expected_segment_paths(directory: Path) -> list[Path]:
    return [directory / f"liver_segment_{index}.nii.gz" for index in range(1, 9)]


def _expected_pancreas_subregion_paths(directory: Path) -> list[Path]:
    return [directory / f"pancreas_{region}.nii.gz" for region in PANCREAS_SUBREGIONS]


def _run_checked(command: list[str], *, home_dir: str | Path | None) -> None:
    environment = os.environ.copy()
    if home_dir is not None:
        environment["TOTALSEG_HOME_DIR"] = str(Path(home_dir).resolve())
    subprocess.run(command, check=True, env=environment)
