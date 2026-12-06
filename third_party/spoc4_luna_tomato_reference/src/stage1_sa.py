
"""Stage 1 simulated annealing for constructing a feasible baseline fleet."""

from __future__ import annotations

import argparse
import copy
import random
from pathlib import Path

import numpy as np

from lta_udp import celestial_morse_code
from search_common import build_decision_vector, mse, save_fleet, spacecraft_signal


class BaselineSimulatedAnnealing:
    def __init__(self, udp, seed: int | None = None):
        self.udp = udp
        self.rng = random.Random(seed)
        self.temperature_max = 1.0
        self.temperature_min = 1e-6
        self.cooling_rate = 0.999993
        self.fleet: list[dict[str, object]] = []
        self.signal_sum = np.zeros_like(udp.target_signal)
        self.current_mse = mse(udp, self.signal_sum)
        self.best_objective = float("inf")
        self.best_fleet: list[dict[str, object]] | None = None
        self.best_feasible_size = float("inf")
        self.best_feasible_fleet: list[dict[str, object]] | None = None

    def objective(self, fleet_size: int, value: float) -> float:
        if value <= self.udp.mse_thresh:
            return float(fleet_size)
        maximum_size = self.udp.max_per_orbit * self.udp.num_orbits
        return maximum_size + 1e3 * (
            np.sqrt(value) - np.sqrt(self.udp.mse_thresh)
        )

    def orbit_count(self, orbit: int) -> int:
        return sum(int(spacecraft["orbit"] == orbit) for spacecraft in self.fleet)

    def initialize(self, fleet_size: int = 80) -> None:
        self.fleet = []
        self.signal_sum = np.zeros_like(self.udp.target_signal)
        while len(self.fleet) < fleet_size:
            orbit = self.rng.randrange(self.udp.num_orbits)
            if self.orbit_count(orbit) >= self.udp.max_per_orbit:
                continue
            phase = self.rng.uniform(0.0, 2.0 * np.pi)
            signal = spacecraft_signal(self.udp, orbit, phase)
            self.fleet.append({"orbit": orbit, "phase": phase, "signal": signal})
            self.signal_sum += signal
        self.current_mse = mse(self.udp, self.signal_sum)

    def run(self, iterations: int, initial_size: int = 80, log_every: int = 10_000):
        self.initialize(initial_size)
        temperature = self.temperature_max
        current_objective = self.objective(len(self.fleet), self.current_mse)

        for iteration in range(1, iterations + 1):
            draw = self.rng.random()
            action: tuple[object, ...]

            if draw < 0.2 and self.fleet:
                index = self.rng.randrange(len(self.fleet))
                spacecraft = self.fleet[index]
                proposed_sum = self.signal_sum - spacecraft["signal"]
                proposed_size = len(self.fleet) - 1
                action = ("remove", index)
            elif draw < 0.4:
                orbit = self.rng.randrange(self.udp.num_orbits)
                if self.orbit_count(orbit) >= self.udp.max_per_orbit:
                    temperature = max(self.temperature_min, temperature * self.cooling_rate)
                    continue
                phase = self.rng.uniform(0.0, 2.0 * np.pi)
                signal = spacecraft_signal(self.udp, orbit, phase)
                proposed_sum = self.signal_sum + signal
                proposed_size = len(self.fleet) + 1
                action = ("add", orbit, phase, signal)
            elif self.fleet:
                index = self.rng.randrange(len(self.fleet))
                spacecraft = self.fleet[index]
                phase = (float(spacecraft["phase"]) + self.rng.gauss(0.0, 0.1)) % (
                    2.0 * np.pi
                )
                signal = spacecraft_signal(self.udp, int(spacecraft["orbit"]), phase)
                proposed_sum = self.signal_sum - spacecraft["signal"] + signal
                proposed_size = len(self.fleet)
                action = ("phase_shift", index, phase, signal)
            else:
                temperature = max(self.temperature_min, temperature * self.cooling_rate)
                continue

            proposed_mse = mse(self.udp, proposed_sum)
            proposed_objective = self.objective(proposed_size, proposed_mse)
            delta = proposed_objective - current_objective
            accepted = delta < 0.0 or self.rng.random() < np.exp(-delta / temperature)

            if accepted:
                self.signal_sum = proposed_sum
                self.current_mse = proposed_mse
                current_objective = proposed_objective
                if action[0] == "remove":
                    del self.fleet[int(action[1])]
                elif action[0] == "add":
                    self.fleet.append(
                        {"orbit": action[1], "phase": action[2], "signal": action[3]}
                    )
                else:
                    index = int(action[1])
                    self.fleet[index]["phase"] = action[2]
                    self.fleet[index]["signal"] = action[3]

                if current_objective < self.best_objective:
                    self.best_objective = current_objective
                    self.best_fleet = copy.deepcopy(self.fleet)

                if (
                    self.current_mse <= self.udp.mse_thresh
                    and len(self.fleet) < self.best_feasible_size
                ):
                    self.best_feasible_size = len(self.fleet)
                    self.best_feasible_fleet = copy.deepcopy(self.fleet)
                    print(
                        f"iteration={iteration} feasible_N={len(self.fleet)} "
                        f"MSE={self.current_mse:.8f}"
                    )

            temperature = max(self.temperature_min, temperature * self.cooling_rate)
            if log_every and iteration % log_every == 0:
                print(
                    f"iteration={iteration} T={temperature:.6g} "
                    f"current_N={len(self.fleet)} current_MSE={self.current_mse:.8f}"
                )

        return self.best_feasible_fleet or self.best_fleet or copy.deepcopy(self.fleet)


def parse_args() -> argparse.Namespace:
    package_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=2_000_000)
    parser.add_argument("--initial-size", type=int, default=80)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--output",
        type=Path,
        default=package_root / "results" / "stage1_output.json",
    )
    parser.add_argument("--log-every", type=int, default=10_000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    udp = celestial_morse_code()
    solver = BaselineSimulatedAnnealing(udp, seed=args.seed)
    fleet = solver.run(args.iterations, args.initial_size, args.log_every)
    size, value = save_fleet(udp, fleet, args.output, "Stage 1 SA solution")

    vector = build_decision_vector(udp, fleet)
    official_objective, _, official_mse = udp.fitness(vector, postprocess=True)
    print(f"saved={args.output}")
    print(f"N={size} MSE={value:.12f} objective={official_objective[0]:.8f}")
    if abs(value - official_mse) > 1e-12:
        raise RuntimeError("Internal and official MSE evaluations do not agree.")


if __name__ == "__main__":
    main()
