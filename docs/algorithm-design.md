# Algorithm Design

## 1. Introduction

The project implements and evaluates multiple optimization algorithms to solve the Luna Tomato Advertising challenge.

The algorithms explore different search strategies for selecting spacecraft, modifying orbital configurations, and optimizing phase values.

All candidate solutions are evaluated using the official fitness function provided with the challenge. The main optimization objective is to minimize the number of spacecraft while satisfying the required signal reconstruction accuracy.

## 2. Solution Representation

A candidate solution is represented as a numerical vector containing two components:

1. Orbit selection values.
2. Phase values associated with the available spacecraft slots.

The problem configuration contains 779 possible orbits, with a maximum of 5 spacecraft per orbit.

The solution vector therefore has a total dimension of:

\[
779 + (779 \times 5) = 4674
\]

The first 779 elements represent the spacecraft selection values for each orbit. The remaining 3895 elements represent phase values.

The official evaluator processes the candidate vector and returns:

- Objective value.
- Number of selected spacecraft.
- Mean Squared Error (MSE).

## 3. Implemented Algorithms

### 3.1 Random Search

Random Search generates candidate solutions randomly and evaluates their fitness.

It provides a baseline for comparing more advanced optimization techniques.

### 3.2 Hill Climbing

Hill Climbing starts from an existing solution and explores neighboring candidates.

A candidate is accepted when it improves the objective according to the optimization criteria.

The process continues until no better neighboring candidate is found or a stopping condition is reached.

### 3.3 Simulated Annealing

Simulated Annealing explores the search space by introducing random modifications to the current solution.

Unlike Hill Climbing, it can occasionally accept worse candidates to reduce the risk of becoming trapped in local optima.

The probability of accepting worse solutions decreases as the temperature is reduced.

### 3.4 Phase Optimization

Phase Optimization focuses on improving the phase values of selected spacecraft while preserving the current fleet configuration.

It searches for phase adjustments that reduce the signal reconstruction error without unnecessarily increasing the number of spacecraft.

### 3.5 Intelligent Orbit Selection

This approach focuses on selecting promising orbital configurations.

It uses information from the current solution and evaluates candidate orbits to guide the selection process.

Its purpose is to identify orbital configurations that can improve signal reconstruction.

### 3.6 Differential Evolution

Differential Evolution is a population-based optimization algorithm.

It creates new candidate solutions through mutation, crossover, and selection.

In this project, it is used in numerical optimization experiments, particularly when searching for promising phase configurations.

### 3.7 Hybrid Adaptive Optimization

Hybrid Adaptive Optimization combines different optimization techniques into a coordinated search process.

The purpose is to benefit from complementary search strategies and improve the quality of candidate solutions.

### 3.8 Adaptive Simulated Annealing

Adaptive Simulated Annealing extends the simulated annealing approach by adapting aspects of the search process.

It explores alternative fleet configurations while controlling the acceptance of candidate solutions.

### 3.9 Variable-Budget Optimization

Variable-Budget Optimization explores solutions with different fleet sizes.

Unlike fixed-budget approaches, it allows the number of spacecraft to change during the search.

Its primary purpose is to investigate whether a smaller feasible fleet can be found.

### 3.10 Cross-Correlation Phase Alignment

Cross-Correlation Phase Alignment uses signal correlation to identify promising phase adjustments.

It attempts to improve the alignment between the generated signal and the target signal.

### 3.11 Joint Phase Optimization

Joint Phase Optimization considers multiple spacecraft phase values simultaneously.

It uses Differential Evolution to search combinations of phase adjustments rather than optimizing each phase independently.

## 4. Fitness Evaluation

Every candidate solution is evaluated using the official fitness function with postprocessing enabled.

The evaluation considers:

- The number of spacecraft.
- The resulting objective value.
- The Mean Squared Error.

A candidate is considered feasible only when its MSE satisfies:

\[
MSE \leq 0.05
\]

The optimization process prioritizes feasible solutions with fewer spacecraft.

## 5. Best Solution Preservation

The project includes a validation step before saving a new candidate as the best solution.

A new candidate replaces the existing best solution only when it is feasible and improves the official objective.

This prevents an unsuccessful optimization run from overwriting a previously validated solution.

The existing best solution is preserved when a new candidate does not satisfy the feasibility constraint or does not improve the objective.


## 6. Experimental Results

The optimization experiments explored different strategies for improving spacecraft configurations.

The final experimental pipeline produced a candidate with 36 spacecraft and an MSE of approximately 0.19299. This candidate did not satisfy the required feasibility threshold of 0.05.

The project also includes the N34 configuration reported in the original ESA SpOC 4 computational supplement.

| Metric | Result |
|---|---:|
| Spacecraft count | 34 |
| Objective value | 34 |
| MSE | 0.04870848708487085 |
| Feasibility threshold | 0.05 |
| Feasible | True |

The N34 decision vector was directly compared with the original trajectory result and confirmed to be numerically identical.

An additional experiment investigated a 33-spacecraft configuration, but its MSE of approximately 0.05572 exceeded the required threshold.

Therefore, N34 remains the best feasible configuration considered in this project. Its inclusion is based on the original computational supplement and independent validation, not a claim that the project's own experimental algorithms independently generated it.

These results do not establish a mathematical proof of global optimality.
