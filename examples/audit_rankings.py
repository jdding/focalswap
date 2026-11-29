"""Audit three synthetic rank exports without loading a model."""

import json
from pathlib import Path

from focalswap import analyze

source = Path(__file__).with_name("rankings.jsonl")
rows = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines()]
print(json.dumps(analyze(rows, bootstrap_iterations=1000), indent=2))
