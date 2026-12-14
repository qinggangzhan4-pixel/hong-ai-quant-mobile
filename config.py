from __future__ import annotations
from pathlib import Path
import yaml

_MODULE_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = _MODULE_DIR / "config.yaml"
if not DEFAULT_CONFIG_PATH.exists():
    DEFAULT_CONFIG_PATH = _MODULE_DIR.parent / "config.yaml"


def load_config(path: str | None = None) -> dict:
    cfg_path = Path(path) if path else DEFAULT_CONFIG_PATH
    with cfg_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)
