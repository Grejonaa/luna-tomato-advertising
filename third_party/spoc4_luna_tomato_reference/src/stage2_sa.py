
"""Stage 2 fixed-budget simulated annealing for fleet compression."""

from __future__ import annotations

import argparse
import copy
import random
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from lta_udp import celestial_morse_code
from search_common import (
    count_on_orbit,
    fleet_signal,
    load_fleet,
    mse,
    save_fleet,
    spacecraft_signal,
)


class FixedBudgetSimulatedAnnealing:
    def __init__(self, udp, fleet, target_budget: int, seed: int | None = None):
        self.udp = udp
        self.rng = random.Random(seed)
        self.target_budget = target_budget
        self.temperature_max = 0.5
        self.temperature_min = 1e-6
        self.cooling_rate = 0.999995
        self.reheat_temperature = 0.5
        self.reheat_after = 100_000
        self.destruction_period = 300_000
        self.fleet = copy.deepcopy(list(fleet))
        if len(self.fleet) < target_budget:
            raise ValueError("The warm start is smaller than the requested budget.")
        self.reduce_to_budget()
        self.signal_sum = fleet_signal(udp, self.fleet)
        self.current_mse = mse(udp, self.signal_sum)
        self.best_fleet = copy.deepcopy(self.fleet)
        self.best_mse = self.current_mse
        self.best_feasible_fleet = (
            copy.deepcopy(self.fleet)
            if self.current_mse <= self.udp.mse_thresh
            else None
        )
        self.best_feasible_mse = (
            self.current_mse if self.best_feasible_fleet is not None else float("inf")
        )

    def reduce_to_budget(self) -> None:
        """Greedily remove spacecraft until the requested budget is reached."""
        while len(self.fleet) > self.target_budget:
            total = fleet_signal(self.udp, self.fleet)
            index = min(
                range(len(self.fleet)),
                key=lambda idx: mse(self.udp, total - self.fleet[idx]["signal"]),
            )
            del self.fleet[index]

    def residual_phase(self, orbit: int, signal_sum: np.ndarray) -> float:
        residual = self.udp.target_signal - np.clip(signal_sum, 0.0, 1.0)
        best_phase = self.rng.uniform(0.0, 2.0 * np.pi)
        best_score = -float("inf")

        for phase in np.linspace(0.0, 2.0 * np.pi, 50, endpoint=False):
            signal = spacecraft_signal(self.udp, orbit, float(phase))
            score = float(np.dot(signal, residual))
            if score > best_score:
                best_phase = float(phase)
                best_score = score

        for phase in np.linspace(best_phase - 0.1, best_phase + 0.1, 10, endpoint=False):
            wrapped = float(phase % (2.0 * np.pi))
            signal = spacecraft_signal(self.udp, orbit, wrapped)
            score = float(np.dot(signal, residual))
            if score > best_score:
                best_phase = wrapped
                best_score = score
        return best_phase

    def random_available_orbit(self, fleet) -> int:
        for _ in range(2 * self.udp.num_orbits):
            orbit = self.rng.randrange(self.udp.num_orbits)
            if count_on_orbit(fleet, orbit) < self.udp.max_per_orbit:
                return orbit
        available = [
            orbit
            for orbit in range(self.udp.num_orbits)
            if count_on_orbit(fleet, orbit) < self.udp.max_per_orbit
        ]
        if not available:
            raise RuntimeError("No orbit has available capacity.")
        return self.rng.choice(available)

    def insert_residual_guided(self, fleet, signal_sum: np.ndarray) -> np.ndarray:
        orbit = self.random_available_orbit(fleet)
        phase = self.residual_phase(orbit, signal_sum)
        signal = spacecraft_signal(self.udp, orbit, phase)
        fleet.append({"orbit": orbit, "phase": phase, "signal": signal})
        return signal_sum + signal

    def replace(self):
        candidate = copy.deepcopy(self.fleet)
        index = self.rng.randrange(len(candidate))
        removed = candidate.pop(index)
        candidate_sum = self.signal_sum - removed["signal"]
        candidate_sum = self.insert_residual_guided(candidate, candidate_sum)
        return candidate, candidate_sum

    def multiswap(self):
        candidate = copy.deepcopy(self.fleet)
        swap_size = 2 if self.rng.random() < 0.8 else 3
        swap_size = min(swap_size, len(candidate))
        indices = sorted(self.rng.sample(range(len(candidate)), swap_size), reverse=True)
        candidate_sum = self.signal_sum.copy()
        for index in indices:
            candidate_sum -= candidate[index]["signal"]
            del candidate[index]
        for _ in range(swap_size):
            candidate_sum = self.insert_residual_guided(candidate, candidate_sum)
        return candidate, candidate_sum

    def phase_shift(self):
        candidate = copy.deepcopy(self.fleet)
        index = self.rng.randrange(len(candidate))
        spacecraft = candidate[index]
        phase = (float(spacecraft["phase"]) + self.rng.gauss(0.0, 0.1)) % (
            2.0 * np.pi
        )
        signal = spacecraft_signal(self.udp, int(spacecraft["orbit"]), phase)
        candidate_sum = self.signal_sum - spacecraft["signal"] + signal
        spacecraft["phase"] = phase
        spacecraft["signal"] = signal
        return candidate, candidate_sum

    def phase_refinement(self, fleet):
        if not fleet:
            empty = np.zeros_like(self.udp.target_signal)
            return fleet, empty, mse(self.udp, empty)

        def objective(phases):
            total = np.zeros_like(self.udp.target_signal)
            for spacecraft, phase in zip(fleet, phases):
                total += spacecraft_signal(
                    self.udp, int(spacecraft["orbit"]), float(phase)
                )
            return mse(self.udp, total)

        initial = np.asarray([spacecraft["phase"] for spacecraft in fleet], dtype=float)
        bounds = [(0.0, 2.0 * np.pi)] * len(fleet)
        result = minimize(
            objective,
            initial,
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": 30, "ftol": 1e-4},
        )

        refined = copy.deepcopy(fleet)
        total = np.zeros_like(self.udp.target_signal)
        for spacecraft, phase in zip(refined, result.x):
            wrapped = float(phase % (2.0 * np.pi))
            signal = spacecraft_signal(self.udp, int(spacecraft["orbit"]), wrapped)
            spacecraft["phase"] = wrapped
            spacecraft["signal"] = signal
            total += signal
        return refined, total, mse(self.udp, total)

    def maybe_refine(self, fleet, signal_sum, value):
        if value <= 1.06 * self.udp.mse_thresh:
            probability = 1.0
        elif value <= 1.20 * self.udp.mse_thresh:
            probability = 0.1
        else:
            probability = 0.0
        if self.rng.random() < probability:
            return self.phase_refinement(fleet)
        return fleet, signal_sum, value

    def destruction_reconstruction(self, count: int) -> None:
        """Remove low-impact spacecraft and greedily reconstruct the same budget."""
        if len(self.fleet) <= count:
            return
        candidate = copy.deepcopy(self.fleet)
        candidate_sum = self.signal_sum.copy()

        for _ in range(count):
            index = min(
                range(len(candidate)),
                key=lambda idx: mse(self.udp, candidate_sum - candidate[idx]["signal"]),
            )
            candidate_sum -= candidate[index]["signal"]
            del candidate[index]

        for _ in range(count):
            sampled = self.rng.sample(
                range(self.udp.num_orbits), min(150, self.udp.num_orbits)
            )
            best = None
            best_value = float("inf")
            for orbit in sampled:
                if count_on_orbit(candidate, orbit) >= self.udp.max_per_orbit:
                    continue
                phase = self.residual_phase(orbit, candidate_sum)
                signal = spacecraft_signal(self.udp, orbit, phase)
                value = mse(self.udp, candidate_sum + signal)
                if value < best_value:
                    best = (orbit, phase, signal)
                    best_value = value
            if best is None:
                candidate_sum = self.insert_residual_guided(candidate, candidate_sum)
            else:
                orbit, phase, signal = best
                candidate.append({"orbit": orbit, "phase": phase, "signal": signal})
                candidate_sum += signal

        self.fleet = candidate
        self.signal_sum = candidate_sum
        self.current_mse = mse(self.udp, candidate_sum)

    def record_best(self, iteration: int) -> bool:
        improved = False
        if self.current_mse < self.best_mse:
            self.best_mse = self.current_mse
            self.best_fleet = copy.deepcopy(self.fleet)
            improved = True
        if (
            self.current_mse <= self.udp.mse_thresh
            and self.current_mse < self.best_feasible_mse
        ):
            self.best_feasible_mse = self.current_mse
            self.best_feasible_fleet = copy.deepcopy(self.fleet)
            print(
                f"iteration={iteration} feasible_N={len(self.fleet)} "
                f"MSE={self.current_mse:.8f}"
            )
            improved = True
        return improved

    def run(self, iterations: int, log_every: int = 10_000):
        temperature = self.temperature_max
        steps_since_improvement = 0

        for iteration in range(1, iterations + 1):
            if iteration % self.destruction_period == 0:
                self.destruction_reconstruction(self.rng.choice((3, 4, 5)))
                self.record_best(iteration)

            draw = self.rng.random()
            if draw < 0.4:
                candidate, candidate_sum = self.replace()
            elif draw < 0.5:
                candidate, candidate_sum = self.multiswap()
            else:
                candidate, candidate_sum = self.phase_shift()

            candidate_mse = mse(self.udp, candidate_sum)
            candidate, candidate_sum, candidate_mse = self.maybe_refine(
                candidate, candidate_sum, candidate_mse
            )
            delta = candidate_mse - self.current_mse
            accepted = delta < 0.0 or self.rng.random() < np.exp(-delta / temperature)

            if accepted:
                self.fleet = candidate
                self.signal_sum = candidate_sum
                self.current_mse = candidate_mse
                if self.record_best(iteration):
                    steps_since_improvement = 0
                else:
                    steps_since_improvement += 1
            else:
                steps_since_improvement += 1

            temperature = max(self.temperature_min, temperature * self.cooling_rate)
            if steps_since_improvement >= self.reheat_after and temperature < 0.05:
                temperature = self.reheat_temperature
                steps_since_improvement = 0

            if log_every and iteration % log_every == 0:
                print(
                    f"iteration={iteration} T={temperature:.6g} "
                    f"N={len(self.fleet)} current_MSE={self.current_mse:.8f} "
                    f"best_MSE={self.best_mse:.8f}"
                )

        return self.best_feasible_fleet or self.best_fleet


def parse_args() -> argparse.Namespace:
    package_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--warm-start",
        type=Path,
        default=package_root / "results" / "baseline_N48.json",
    )
    parser.add_argument("--target-budget", type=int, default=34)
    parser.add_argument("--iterations", type=int, default=2_000_000)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--log-every", type=int, default=10_000)
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    package_root = Path(__file__).resolve().parents[1]
    output = args.output or (
        package_root / "results" / f"stage2_output_N{args.target_budget}.json"
    )
    udp = celestial_morse_code()
    warm_start = load_fleet(udp, args.warm_start)
    solver = FixedBudgetSimulatedAnnealing(
        udp, warm_start, target_budget=args.target_budget, seed=args.seed
    )
    fleet = solver.run(args.iterations, args.log_every)
    size, value = save_fleet(udp, fleet, output, "Stage 2 SA solution")
    print(f"saved={output}")
    print(f"N={size} MSE={value:.12f} feasible={value <= udp.mse_thresh}")


if __name__ == "__main__":
    main()
