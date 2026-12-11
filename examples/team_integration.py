#!/usr/bin/env python3
"""Ejemplo de consumo del catálogo y del predictor, sin iniciar un servidor."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.etl_eda import load_clean_movies, to_api_records
from backend.probabilistic_model import ProbabilisticPredictor, read_json


def integration_example(root: Path = ROOT) -> dict:
    root = Path(root).resolve()
    movies = load_clean_movies(root)
    predictor = ProbabilisticPredictor.load(root)
    fields = ("id", "title", "genres", "runtime", "vote_average", "vote_count", "poster_url")
    cards = [{name: row[name] for name in fields} for row in to_api_records(movies, limit=3)]
    request = read_json(root / "examples/probabilistic_request.json")
    return {
        "catalogue_rows": len(movies),
        "sample_movies": cards,
        "probabilistic_result": predictor.predict(request),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    try:
        result = integration_example(args.root)
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"No se pudo ejecutar el ejemplo: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
