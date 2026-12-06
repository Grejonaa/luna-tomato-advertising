
"""Shared utilities for the two simulated-annealing search stages."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np


Spacecraft = dict[str, object]


def spacecraft_signal(udp, orbit: int, phase: float) -> np.ndarray:
    """Return the un-clipped occultation signal of one spacecraft."""
    two_pi = 2.0 * np.pi
    if orbit < udp.num_dro:
        frequency = udp.frequencies_dro[orbit]
        start = (two_pi - phase) / two_pi / frequency
        return udp.amplitudes_dro[orbit] * udp._repeating_box_window(
            udp.t, start, frequency=frequency
        )

    if orbit < udp.num_dro + udp.num_lyap:
        local = orbit - udp.num_dro
        frequency_1 = udp.frequencies_lyap[local]
        frequency_2 = udp.frequencies_lyap[udp.num_lyap + local]
        signal_1 = udp.amplitudes_lyap[local] * udp._repeating_box_window(
            udp.t, (two_pi - phase) / two_pi / frequency_1, frequency=frequency_1
        )
        signal_2 = udp.amplitudes_lyap[udp.num_lyap + local] * udp._repeating_box_window(
            udp.t, (phase + np.pi) / frequency_2, frequency=frequency_2
        )
        return signal_1 + signal_2

    local = orbit - udp.num_dro - udp.num_lyap
    frequency_1 = udp.frequencies_axial[local]
    frequency_2 = udp.frequencies_axial[udp.num_axial + local]
    signal_1 = udp.amplitudes_axial[local] * udp._repeating_box_window(
        udp.t, (two_pi - phase) / two_pi / frequency_1, frequency=frequency_1
    )
    signal_2 = udp.amplitudes_axial[udp.num_axial + local] * udp._repeating_box_window(
        udp.t, (phase + np.pi) / frequency_2, frequency=frequency_2
    )
    return signal_1 + signal_2


def fleet_signal(udp, fleet: Iterable[Spacecraft]) -> np.ndarray:
    total = np.zeros_like(udp.target_signal)
    for spacecraft in fleet:
        total += spacecraft["signal"]
    return total


def mse(udp, signal_sum: np.ndarray) -> float:
    reconstructed = np.clip(signal_sum, 0.0, 1.0)
    return float(np.mean((reconstructed - udp.target_signal) ** 2))


def count_on_orbit(fleet: Iterable[Spacecraft], orbit: int) -> int:
    return sum(int(spacecraft["orbit"] == orbit) for spacecraft in fleet)


def build_decision_vector(udp, fleet: Iterable[Spacecraft]) -> np.ndarray:
    vector = np.zeros(udp.num_orbits * (udp.max_per_orbit + 1))
    counts = np.zeros(udp.num_orbits, dtype=int)
    for spacecraft in fleet:
        orbit = int(spacecraft["orbit"])
        phase = float(spacecraft["phase"])
        slot = counts[orbit]
        if slot >= udp.max_per_orbit:
            raise ValueError(f"Orbit {orbit} exceeds capacity {udp.max_per_orbit}.")
        vector[orbit] += 1
        vector[udp.num_orbits + orbit * udp.max_per_orbit + slot] = phase
        counts[orbit] += 1
    return vector


def fleet_from_decision_vector(udp, vector: np.ndarray) -> list[Spacecraft]:
    selections, phases = udp._decode_chromosome(np.asarray(vector, dtype=float))
    fleet: list[Spacecraft] = []
    for orbit, selected in enumerate(selections):
        for slot in range(int(selected)):
            phase = float(phases[orbit * udp.max_per_orbit + slot])
            fleet.append(
                {
                    "orbit": orbit,
                    "phase": phase,
                    "signal": spacecraft_signal(udp, orbit, phase),
                }
            )
    return fleet


def load_fleet(udp, path: Path) -> list[Spacecraft]:
    with Path(path).open(encoding="utf-8") as handle:
        payload = json.load(handle)
    entry = payload[0] if isinstance(payload, list) else payload
    return fleet_from_decision_vector(udp, np.asarray(entry["decisionVector"], dtype=float))


def save_fleet(udp, fleet: Iterable[Spacecraft], path: Path, name: str) -> tuple[int, float]:
    fleet = list(fleet)
    vector = build_decision_vector(udp, fleet)
    _, size, value = udp.fitness(vector, postprocess=True)
    payload = [
        {
            "decisionVector": vector.tolist(),
            "problem": "tie-breaker",
            "challenge": "spoc-4-luna-tomato-advertising",
            "name": name,
            "description": f"{name}: N={int(size)}, MSE={value:.12g}",
        }
    ]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")
    return int(size), float(value)
