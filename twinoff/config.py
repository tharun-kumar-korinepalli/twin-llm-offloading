import os
from dataclasses import dataclass
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PROFILES = ROOT / "profiles"
EDGE_NAME = os.environ.get("TWINOFF_EDGE", "").strip()
EDGE_DIR = f"edge_{EDGE_NAME}" if EDGE_NAME else "edge"
RESULTS = ROOT / "results" / EDGE_NAME if EDGE_NAME else ROOT / "results"
FIGURES = ROOT / "figures" / EDGE_NAME if EDGE_NAME else ROOT / "figures"
REPORT = RESULTS / "RESULTS.md" if EDGE_NAME else ROOT / "RESULTS.md"


def load_params(path=None):
    raw = yaml.safe_load(Path(path or ROOT / "config" / "params.yaml").read_text())
    return {key: entry["value"] for key, entry in raw.items()}


def load_sources(path=None):
    raw = yaml.safe_load(Path(path or ROOT / "config" / "params.yaml").read_text())
    return {key: entry["source"] for key, entry in raw.items()}


@dataclass(frozen=True)
class ServiceClass:
    name: str
    trace: str
    ttft_slo_s: float
    tpot_slo_s: float

    def scaled(self, scale):
        return ServiceClass(self.name, self.trace, self.ttft_slo_s * scale, self.tpot_slo_s * scale)


def service_classes(params, scale=1.0):
    return tuple(ServiceClass(**c).scaled(scale) for c in params["classes"])
