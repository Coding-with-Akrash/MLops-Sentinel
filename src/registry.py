"""Model version registry: persists trained artifacts with a metrics manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


class ModelRegistry:
    """Versioned model registry. Each registration creates a versioned folder
    containing the model artifact, metrics manifest, and metadata."""

    def __init__(self, registry_dir: str = "models") -> None:
        self.registry_dir = Path(registry_dir)
        self.registry_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.registry_dir / "manifest.json"

    def _load_manifest(self) -> dict[str, Any]:
        if self.manifest_path.exists():
            with open(self.manifest_path, "r", encoding="utf-8") as fh:
                return json.load(fh)
        return {"versions": [], "latest": None}

    def _save_manifest(self, manifest: dict[str, Any]) -> None:
        with open(self.manifest_path, "w", encoding="utf-8") as fh:
            json.dump(manifest, fh, indent=2)

    def register(
        self,
        model_path: str | Path,
        metrics_path: str | Path | None = None,
        version: str | None = None,
    ) -> dict[str, Any]:
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(f"Model artifact not found: {model_path}")

        if version is None:
            version = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

        version_dir = self.registry_dir / version
        version_dir.mkdir(parents=True, exist_ok=True)

        # Copy artifact
        artifact_dest = version_dir / "model.npz"
        shutil.copy2(model_path, artifact_dest)
        artifact_hash = file_sha256(artifact_dest)

        # Copy metrics if provided
        metrics_dest = version_dir / "metrics.json"
        metrics: dict[str, Any] = {}
        if metrics_path is not None:
            metrics_path = Path(metrics_path)
            if metrics_path.exists():
                shutil.copy2(metrics_path, metrics_dest)
                with open(metrics_path, "r", encoding="utf-8") as fh:
                    metrics = json.load(fh)

        entry = {
            "version": version,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "model_path": str(artifact_dest),
            "artifact_sha256": artifact_hash,
            "metrics": metrics,
        }

        manifest = self._load_manifest()
        manifest["versions"].append(entry)
        manifest["latest"] = version
        self._save_manifest(entry)

        print(f"Registered model version {version} -> {artifact_dest}")
        return entry

    def latest(self) -> dict[str, Any] | None:
        manifest = self._load_manifest()
        if manifest.get("latest") is None:
            return None
        for v in manifest["versions"]:
            if v["version"] == manifest["latest"]:
                return v
        return None

    def load_latest_model(self) -> tuple[str, dict[str, Any]]:
        entry = self.latest()
        if entry is None:
            raise FileNotFoundError("No registered models found")
        return entry["model_path"], entry


def main() -> None:
    parser = argparse.ArgumentParser(description="Register a trained model version")
    parser.add_argument("--register", required=True, help="Path to model.npz artifact")
    parser.add_argument("--metrics", default=None, help="Path to metrics.json")
    parser.add_argument("--out", default="models", help="Registry output directory")
    parser.add_argument("--version", default=None, help="Optional version tag")
    args = parser.parse_args()

    registry = ModelRegistry(registry_dir=args.out)
    registry.register(model_path=args.register, metrics_path=args.metrics, version=args.version)


if __name__ == "__main__":
    main()