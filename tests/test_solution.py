import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from solution import (
    create_random_solution,
    validate_solution,
    get_solution_info,
)


class TestSolution(unittest.TestCase):

    def setUp(self):
        self.udp = SimpleNamespace(
            num_orbits=4,
            max_per_orbit=2
        )

        self.valid_solution = np.array([
            1, 0, 2, 0,
            0.5, 1.0, 2.0, 3.0,
            4.0, 5.0, 1.5, 2.5
        ])

    def test_valid_solution(self):
        self.assertTrue(
            validate_solution(self.valid_solution, self.udp)
        )

    def test_incorrect_dimension(self):
        solution = np.zeros(5)

        with self.assertRaises(ValueError):
            validate_solution(solution, self.udp)

    def test_negative_spacecraft_selection(self):
        solution = self.valid_solution.copy()
        solution[0] = -1

        with self.assertRaises(ValueError):
            validate_solution(solution, self.udp)

    def test_selection_above_maximum(self):
        solution = self.valid_solution.copy()
        solution[0] = 3

        with self.assertRaises(ValueError):
            validate_solution(solution, self.udp)

    def test_fractional_selection(self):
        solution = self.valid_solution.copy()
        solution[0] = 1.5

        with self.assertRaises(ValueError):
            validate_solution(solution, self.udp)

    def test_negative_phase(self):
        solution = self.valid_solution.copy()
        solution[4] = -0.1

        with self.assertRaises(ValueError):
            validate_solution(solution, self.udp)

    def test_phase_above_two_pi(self):
        solution = self.valid_solution.copy()
        solution[4] = 2 * np.pi + 0.1

        with self.assertRaises(ValueError):
            validate_solution(solution, self.udp)

    def test_random_solution_dimension(self):
        solution = create_random_solution(
            self.udp,
            selected_orbits=2,
            rng=np.random.default_rng(42)
        )

        expected_dimension = (
            self.udp.num_orbits *
            (1 + self.udp.max_per_orbit)
        )

        self.assertEqual(len(solution), expected_dimension)

    def test_random_solution_selection_count(self):
        solution = create_random_solution(
            self.udp,
            selected_orbits=2,
            rng=np.random.default_rng(42)
        )

        selections = solution[:self.udp.num_orbits]

        self.assertEqual(np.count_nonzero(selections), 2)

    def test_solution_info(self):
        info = get_solution_info(
            self.valid_solution,
            self.udp
        )

        self.assertEqual(info["selected_orbits"], 2)
        self.assertEqual(info["total_spacecraft"], 3)
        self.assertEqual(info["dimension"], 12)


if __name__ == "__main__":
    unittest.main()
