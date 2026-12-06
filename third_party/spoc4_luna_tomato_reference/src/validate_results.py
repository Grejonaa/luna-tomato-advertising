
"""Validate the reported solution files with the official SpOC 4 evaluator."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from lta_udp import celestial_morse_code


EXPECTED = {
    "baseline_N48.json": (48, 0.048339483394833946),
    "best_N34.json": (34, 0.04870848708487085),
    "lowest_mse_N37.json": (37, 0.045018),
    "best_attempt_N33.json": (33, 0.055720),
}


def load_vector(path: Path) -> np.ndarray:
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    entry = payload[0] if isinstance(payload, list) else payload
    return np.asarray(entry["decisionVector"], dtype=float)


def validate(udp, path: Path) -> tuple[int, float, float]:
    objective, size, value = udp.fitness(load_vector(path), postprocess=True)
    return int(size), float(value), float(objective[0])


def parse_args() -> argparse.Namespace:
    package_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "paths",
        type=Path,
        nargs="*",
        default=[
            package_root / "results" / "baseline_N48.json",
            package_root / "results" / "best_N34.json",
            package_root / "results" / "lowest_mse_N37.json",
            package_root / "results" / "best_attempt_N33.json",
        ],
    )
    parser.add_argument(
        "--check-reported",
        action="store_true",
        help="Fail if a bundled file differs from its recorded size or MSE.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    udp = celestial_morse_code()
    failed = False
    for path in args.paths:
        size, value, objective = validate(udp, path)
        feasible = value <= udp.mse_thresh
        print(
            f"{path.name}: N={size}, MSE={value:.15f}, "
            f"objective={objective:.12g}, feasible={feasible}"
        )
        if args.check_reported and path.name in EXPECTED:
            expected_size, expected_mse = EXPECTED[path.name]
            tolerance = 5e-7 if path.name not in {"baseline_N48.json", "best_N34.json"} else 1e-12
            if size != expected_size or abs(value - expected_mse) > tolerance:
                failed = True
                print(
                    f"ERROR: expected N={expected_size}, MSE={expected_mse:.15f}"
                )
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
