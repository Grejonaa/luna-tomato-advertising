# Luna Tomato Advertising

**Design and Analysis of Algorithms – University Project**

## 1. Project Overview

Luna Tomato Advertising is an optimization project based on the ESA OPTIMISE SpOC 4 challenge.

The objective is to design a fleet of spacecraft that communicates the message **"Tomatoes for sale"** using Morse code through lunar occultations.

Each spacecraft follows a specific orbit and phase. By coordinating the spacecraft fleet, the system attempts to reproduce the target Morse-code signal while minimizing the number of spacecraft required.

The project focuses on implementing, comparing, and analyzing different optimization algorithms to find an efficient and feasible solution.

## 2. Optimization Objective

The main goal is to minimize the number of spacecraft while satisfying the signal reconstruction constraint.

A solution is considered feasible when:

\[
MSE \leq 0.05
\]

The optimization prioritizes:

- Minimizing the total number of spacecraft.
- Satisfying the required Mean Squared Error (MSE) threshold.
- Preserving solution feasibility when comparing candidate solutions.

The official fitness evaluator provided with the challenge is used to validate solutions.

## 3. Algorithms Implemented

The project implements and explores the following optimization techniques:

- Random Search
- Hill Climbing
- Simulated Annealing
- Phase Optimization
- Intelligent Orbit Selection
- Differential Evolution
- Hybrid Adaptive Optimization
- Adaptive Simulated Annealing
- Variable-Budget Optimization
- Cross-Correlation Phase Alignment
- Joint Phase Optimization

These approaches explore different strategies for selecting spacecraft, modifying orbital configurations, and refining phase values.

## 4. Best Feasible Result

The best feasible solution found during the experiments contains:

| Metric | Result |
|---|---:|
| Number of spacecraft | **34** |
| Mean Squared Error (MSE) | **0.0487084871** |
| Feasibility threshold | 0.05 |
| Feasible | Yes |

This solution satisfies the official feasibility constraint while using 34 spacecraft.

A separate solution with 37 spacecraft achieved a lower MSE of 0.0450184502. However, the 34-spacecraft solution provides a better result under the primary objective of minimizing fleet size.

This represents the best feasible solution found in the conducted experiments; it is not a mathematical proof of global optimality.

## 5. Project Structure

```text
luna-tomato-advertising/
│
├── algorithms/
│   ├── random_search.py
│   ├── hill_climbing.py
│   ├── simulated_annealing.py
│   ├── phase_optimization.py
│   ├── intelligent_orbit_selection.py
│   ├── differential_evolution.py
│   ├── hybrid_adaptive_optimization.py
│   ├── adaptive_simulated_annealing.py
│   ├── variable_budget_optimization.py
│   ├── cross_correlation_alignment.py
│   └── joint_phase_optimization.py
│
├── data/
│   └── spoc4/
│       └── cmc/
│
├── docs/
│   ├── problem-description.md
│   ├── algorithm-design.md
│   └── complexity-analysis.md
│
├── results/
│   ├── plots/
│   ├── reference/
│   └── variable_budget/
│
├── src/
│   ├── celestial_morse_code.py
│   ├── main.py
│   ├── objective.py
│   ├── problem_setup.py
│   ├── solution.py
│   ├── visualization.py
│   └── ...
│
├── tests/
│   └── test_solution.py
│
├── environment.yml
├── requirements.txt
├── .gitignore
└── README.md
```

## 6. Technologies and Dependencies

The project is implemented in **Python 3.13**.

Main technologies and libraries:

- Python
- NumPy
- SciPy
- Matplotlib
- heyoka

The `heyoka` library is used for the numerical and orbital computations required by the challenge.

## 7. Installation

The recommended setup uses Conda.

Create the environment:

```bash
conda env create -f environment.yml
```

Activate it:

```bash
conda activate luna-tomato
```

The `environment.yml` file specifies the Python version and the dependencies required to run the complete project.

The `requirements.txt` file lists the additional Python packages NumPy, SciPy, and Matplotlib. It does not replace the complete Conda environment because `heyoka` is managed separately through Conda.

## 8. Running the Project

From the project root directory, run:

```bash
python src/main.py
```

The main script executes the optimization workflow and evaluates candidate solutions using the official fitness function.

**Note:** Running this command starts the optimization process again. It is not necessary to run it merely to inspect the already saved best solution.

## 9. Best Solution and Validation

The validated best solution is stored at:

```text
results/plots/best_solution.npy
```

The solution was evaluated using the official fitness function with postprocessing enabled.

Validation result:

- Spacecraft: 34
- Objective: 34
- MSE: 0.048708487085
- Feasibility threshold: 0.05
- Feasible: True

The project also includes reference solutions, optimization reports, and comparison utilities for examining experimental results.

## 10. Conclusion

This project investigates the application of optimization algorithms to a spacecraft coordination problem.

Different approaches were implemented and evaluated using the official fitness function. The experiments resulted in a feasible solution with 34 spacecraft and an MSE of approximately 0.04871.

The project demonstrates the practical application of search and optimization techniques, algorithm comparison, and performance evaluation in a computational problem inspired by space communication.