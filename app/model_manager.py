"""Multi-checkpoint model manager sharing one tile cache and HTTP session."""

from __future__ import annotations

import os
from pathlib import Path
import threading
from typing import Any

import requests
from requests.adapters import HTTPAdapter

from app.config import DEFAULT_CHECKPOINTS_DIR, Settings
from app.inference import TreeDetectorService, resolve_device
from app.tiles import TileCache


class ModelManager:
    """Discovers and manages multiple .pt checkpoints inside checkpoints_dir."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.device = resolve_device(settings.device)
        self.session = requests.Session()
        adapter = HTTPAdapter(pool_connections=16, pool_maxsize=16)
        self.session.mount("https://", adapter)
        self.session.mount("http://", adapter)
        self.tile_cache = TileCache(max_entries=settings.tile_cache_size)
        self._lock = threading.Lock()
        self.services: dict[str, TreeDetectorService] = {}
        self.default_name: str = os.path.basename(settings.ckpt_path)
        self.reload_all()

    def _discover_checkpoints(self) -> dict[str, str]:
        found: dict[str, str] = {}
        explicit_path = Path(self.settings.ckpt_path)
        ckpt_dir = Path(self.settings.checkpoints_dir)

        use_dir_scan = (
            explicit_path.parent.resolve() == ckpt_dir.resolve()
            or self.settings.checkpoints_dir != str(DEFAULT_CHECKPOINTS_DIR)
        )
        if use_dir_scan and ckpt_dir.is_dir():
            for pt_file in sorted(ckpt_dir.glob("*.pt")):
                if pt_file.is_file():
                    found[pt_file.name] = str(pt_file)

        if explicit_path.exists() and explicit_path.name not in found:
            found[explicit_path.name] = str(explicit_path)
        return found

    def _pick_default_name(self, services: dict[str, TreeDetectorService]) -> str:
        if self.settings.default_model and self.settings.default_model in services:
            return self.settings.default_model
        # Prefer explicit settings.ckpt_path when it points outside the default checkpoints dir
        explicit_path = Path(self.settings.ckpt_path)
        if explicit_path.parent.resolve() != Path(self.settings.checkpoints_dir).resolve():
            if explicit_path.name in services:
                return explicit_path.name
        # Prefer crown_best.pt or any loaded crown checkpoint if present alongside legacy best.pt
        if "crown_best.pt" in services and services["crown_best.pt"].is_ready:
            return "crown_best.pt"
        for name, svc in services.items():
            if svc.is_ready and svc.model_type == "crown":
                return name
        if explicit_path.name in services:
            return explicit_path.name
        for name, svc in services.items():
            if svc.is_ready:
                return name
        return explicit_path.name

    def reload_all(self) -> None:
        """Rescan checkpoints_dir and reload every discovered .pt checkpoint."""
        with self._lock:
            discovered = self._discover_checkpoints()
            new_services: dict[str, TreeDetectorService] = {}
            for name, path in discovered.items():
                new_services[name] = TreeDetectorService(
                    self.settings,
                    ckpt_path=path,
                    model_name=name,
                    session=self.session,
                    tile_cache=self.tile_cache,
                )
            self.services = new_services
            self.default_name = self._pick_default_name(new_services)

    def get_default_service(self) -> TreeDetectorService | None:
        return self.services.get(self.default_name)

    def resolve_service(self, model_name: str | None) -> tuple[str, TreeDetectorService]:
        """Return (name, service) for an explicit model name or the active default."""
        target = model_name.strip() if model_name else self.default_name
        if not target or target not in self.services:
            if not self.services and not model_name:
                raise FileNotFoundError(f"Model checkpoint not found at: {self.settings.ckpt_path}")
            avail = ", ".join(sorted(self.services.keys())) or "none"
            raise KeyError(f"Model '{target}' not found. Available models: {avail}.")
        return target, self.services[target]

    def list_models(self) -> list[dict[str, Any]]:
        return [
            {
                "name": name,
                "path": svc.ckpt_path,
                "model_loaded": svc.is_ready,
                "model_type": svc.model_type,
                "device": svc.device,
                "load_error": svc.load_error,
                "model_meta": svc.meta,
                "is_default": name == self.default_name,
            }
            for name, svc in sorted(self.services.items())
        ]

    def close(self) -> None:
        self.session.close()
