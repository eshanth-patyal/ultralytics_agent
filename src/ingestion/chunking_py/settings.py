from pathlib import Path

import yaml

from agent.settings import PROJECT_ROOT

REPO_ROOT = Path("/home/eshanth/ultralytics_bot/ultralytics-8.4.7")

CONFIG_PATH = PROJECT_ROOT / "config" / "chunking_py.yaml"
METADATA_PATH = PROJECT_ROOT / "metas_extension_wise" / "metas_PY.json"

with CONFIG_PATH.open("r", encoding="utf-8") as file:
    CONFIG = yaml.safe_load(file)

CHUNKING_CONFIG = CONFIG["chunking"]