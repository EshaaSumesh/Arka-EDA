"""Configuration loading.

Loads the YAML run configuration and resolves all relative paths against the
repository root, so the source never hardcodes paths or magic numbers.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


def repo_root() -> Path:
    """Return the repository root, the parent of the src/ tree."""
    # src/arka/config.py -> src/arka -> src -> repo root
    return Path(__file__).resolve().parents[2]


def _resolve(base: Path, value: str | None) -> Path | None:
    if value is None:
        return None
    p = Path(value)
    if p.is_absolute():
        return p
    return (base / p).resolve()


@dataclass
class Config:
    """Parsed run configuration with paths resolved to absolute."""

    raw: dict[str, Any]
    root: Path
    config_dir: Path

    @property
    def day(self) -> str:
        return self.raw["day"]

    @property
    def label(self) -> str:
        return self.raw["label"]

    @property
    def seed(self) -> int:
        return int(self.raw.get("seed", 0))

    def solexs_detector(self) -> str:
        return self.raw["solexs"].get("detector", "SDD2")

    def solexs_lc_path(self) -> Path:
        return _resolve(self.config_dir, self.raw["solexs"]["lc"])

    def solexs_gti_path(self) -> Path:
        return _resolve(self.config_dir, self.raw["solexs"]["gti"])

    def hel1os_detector(self) -> str:
        return self.raw["hel1os"]["detector"]

    def hel1os_window_dirs(self) -> list[Path]:
        return [_resolve(self.config_dir, w) for w in self.raw["hel1os"]["windows"]]

    def hel1os_gap_seconds(self) -> float:
        return float(self.raw["hel1os"]["gap_seconds"])

    def cadence_seconds(self) -> float:
        return float(self.raw["grid"]["cadence_seconds"])

    def outputs_dir(self) -> Path:
        # Outputs resolve against the repository root so they always land in
        # arka/outputs regardless of where the config file lives.
        d = _resolve(self.root, self.raw["outputs"]["dir"])
        d.mkdir(parents=True, exist_ok=True)
        return d

    def hel1os_energy_band_kev(self) -> tuple[float, float]:
        band = self.raw["hel1os"].get("energy_band_kev", [5.0, 20.0])
        return float(band[0]), float(band[1])

    def analysis_window_utc(self) -> list[str] | None:
        return self.raw.get("neupert", {}).get("analysis_window_utc")

    def detect_cfg(self, channel: str) -> dict[str, Any]:
        """Detection parameters for 'soft' or 'hard'."""
        return dict(self.raw.get("detect", {}).get(channel, {}))

    def catalogue_cfg(self) -> dict[str, Any]:
        return dict(self.raw.get("catalogue", {}))

    def forecast_cfg(self) -> dict[str, Any]:
        return dict(self.raw.get("forecast", {}))

    def replay_cfg(self) -> dict[str, Any]:
        return dict(self.raw.get("replay", {}))


def load_config(config_path: str | Path) -> Config:
    """Load a YAML config. Relative paths inside resolve against the config's dir."""
    config_path = Path(config_path).resolve()
    with open(config_path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return Config(raw=raw, root=repo_root(), config_dir=config_path.parent)
