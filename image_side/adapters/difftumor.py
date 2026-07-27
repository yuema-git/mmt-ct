from __future__ import annotations

import os
import random
import hashlib
import sys
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..schema import ModelInput, ModelOutput


_DIFFTUMOR_RUNTIME_LOCK = threading.RLock()


@dataclass
class DiffTumorModel:
    """Conditioned inference adapter around the official DiffTumor models."""

    repo_root: Path
    weights_root: Path
    device: str = "cuda:0"
    ddim_steps: int = 50
    _models: dict[str, tuple[Any, Any, Any]] = field(default_factory=dict, init=False, repr=False)
    _validated_assets: dict[str, str] | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        self.repo_root = Path(self.repo_root)
        self.weights_root = Path(self.weights_root)

    @property
    def name(self) -> str:
        return "difftumor"

    def validate_assets(self) -> dict[str, str]:
        if self._validated_assets is not None:
            return dict(self._validated_assets)
        paths = {"autoencoder": self.weights_root / "AutoencoderModel" / "AutoencoderModel.ckpt"}
        for organ in ("liver", "kidney", "pancreas"):
            for stage in ("early", "noearly"):
                paths[f"{organ}_{stage}"] = self.weights_root / "DiffusionModel" / f"{organ}_{stage}.pt"
        missing = [str(path) for path in paths.values() if not path.is_file()]
        if missing:
            raise FileNotFoundError("missing_difftumor_assets: " + ", ".join(missing))
        step3 = self.repo_root / "STEP3.SegmentationModel"
        if not (step3 / "TumorGeneration" / "utils.py").is_file():
            raise FileNotFoundError(f"missing_difftumor_code: {step3}")
        manifest = self.weights_root.parent / "SHA256SUMS.current.txt"
        expected_hashes = load_sha256_manifest(manifest)
        for name, path in paths.items():
            resolved = path.resolve()
            expected = expected_hashes.get(resolved)
            if expected is None:
                raise ValueError(f"difftumor_asset_missing_from_checksum_manifest:{name}:{path}")
            actual = sha256_file(path)
            if actual != expected:
                raise ValueError(f"difftumor_asset_checksum_mismatch:{name}:{path}")
        self._validated_assets = {name: str(path) for name, path in paths.items()}
        return dict(self._validated_assets)

    def generate(self, model_input: ModelInput) -> ModelOutput:
        torch = __import__("torch")
        with _DIFFTUMOR_RUNTIME_LOCK:
            python_state = random.getstate()
            numpy_state = np.random.get_state()
            devices: list[int] = []
            if torch.cuda.is_available() and str(self.device).startswith("cuda"):
                device = torch.device(self.device)
                devices = [device.index if device.index is not None else torch.cuda.current_device()]
            try:
                with torch.random.fork_rng(devices=devices, enabled=True):
                    random.seed(model_input.seed)
                    np.random.seed(model_input.seed & 0xFFFFFFFF)
                    torch.manual_seed(model_input.seed)
                    if torch.cuda.is_available():
                        torch.cuda.manual_seed_all(model_input.seed)
                    return self._generate_locked(model_input, torch)
            finally:
                random.setstate(python_state)
                np.random.set_state(numpy_state)

    def _generate_locked(self, model_input: ModelInput, torch: Any) -> ModelOutput:
        self.validate_assets()
        vqgan, early_tester, noearly_sampler = self._load(model_input.organ)
        ct = torch.from_numpy(model_input.normalized_ct[None, None].astype(np.float32)).to(self.device)
        lesion = torch.from_numpy(model_input.lesion_condition_mask[None, None].astype(np.float32)).to(self.device)
        with torch.inference_mode():
            volume = ct * 2.0 - 1.0
            masked_volume = volume * (1.0 - lesion)
            masked_volume = masked_volume.permute(0, 1, -1, -3, -2)
            mask = (lesion * 2.0 - 1.0).permute(0, 1, -1, -3, -2)
            latent = vqgan.encode(masked_volume, quantize=False, include_embeddings=True)
            minimum = vqgan.codebook.embeddings.min()
            maximum = vqgan.codebook.embeddings.max()
            latent = ((latent - minimum) / (maximum - minimum)) * 2.0 - 1.0
            condition = torch.cat((latent, torch.nn.functional.interpolate(mask, size=latent.shape[-3:])), dim=1)
            if model_input.stage == "early":
                early_tester.ema_model.eval()
                sample = early_tester.ema_model.sample(batch_size=1, cond=condition)
            else:
                samples, _ = noearly_sampler.sample(
                    S=self.ddim_steps, conditioning=condition, batch_size=1,
                    shape=latent.shape[-4:], verbose=False,
                )
                samples = ((samples + 1.0) / 2.0) * (maximum - minimum) + minimum
                sample = vqgan.decode(samples, quantize=True)
            normalized = torch.clamp((sample + 1.0) / 2.0, 0.0, 1.0)
            normalized = normalized.permute(0, 1, -2, -1, -3)[0, 0].detach().cpu().numpy().astype(np.float32)
        checkpoint = self.weights_root / "DiffusionModel" / f"{model_input.organ}_{model_input.stage}.pt"
        return ModelOutput(normalized, {
            "autoencoder_checkpoint": str(self.weights_root / "AutoencoderModel" / "AutoencoderModel.ckpt"),
            "diffusion_checkpoint": str(checkpoint),
            "ddim_steps": self.ddim_steps if model_input.stage == "noearly" else None,
            "official_preprocessing": "clip_-175_250_to_0_1",
            "conditioned_by_external_roi_mask": True,
        })

    def warmup(self, organ: str) -> dict[str, Any]:
        """Load one organ's official models for deployment validation."""
        if organ not in {"liver", "kidney", "pancreas"}:
            raise ValueError("unsupported_organ")
        with _DIFFTUMOR_RUNTIME_LOCK:
            self.validate_assets()
            self._load(organ)
        return {"organ": organ, "device": self.device, "loaded_model_groups": len(self._models)}

    def _load(self, organ: str):
        if organ in self._models:
            return self._models[organ]
        step3 = self.repo_root / "STEP3.SegmentationModel"
        with working_directory(step3):
            sys.path.insert(0, str(step3))
            try:
                from TumorGeneration.utils import synt_model_prepare

                models = synt_model_prepare(
                    device=__import__("torch").device(self.device),
                    vqgan_ckpt=str(self.weights_root / "AutoencoderModel" / "AutoencoderModel.ckpt"),
                    diffusion_ckpt=str(self.weights_root / "DiffusionModel") + os.sep,
                    organ=organ,
                )
            finally:
                if sys.path and sys.path[0] == str(step3):
                    sys.path.pop(0)
        self._models[organ] = models
        return models


@contextmanager
def working_directory(path: Path):
    previous = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


def load_sha256_manifest(path: Path) -> dict[Path, str]:
    if not path.is_file():
        raise FileNotFoundError(f"missing_model_checksum_manifest:{path}")
    entries: dict[Path, str] = {}
    for line_number, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(maxsplit=1)
        if len(parts) != 2 or len(parts[0]) != 64:
            raise ValueError(f"invalid_model_checksum_manifest_line:{path}:{line_number}")
        digest, raw_asset = parts
        if any(character not in "0123456789abcdefABCDEF" for character in digest):
            raise ValueError(f"invalid_model_checksum_manifest_digest:{path}:{line_number}")
        asset_text = raw_asset.lstrip("*").strip()
        asset = Path(asset_text)
        resolved = asset.resolve() if asset.is_absolute() else (path.parent / asset).resolve()
        if resolved in entries:
            raise ValueError(f"duplicate_model_checksum_manifest_path:{resolved}")
        entries[resolved] = digest.lower()
    return entries


def sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()
