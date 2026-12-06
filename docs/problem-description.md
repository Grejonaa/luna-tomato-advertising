# Problem Description

## 1. Introduction

Luna Tomato Advertising is based on the ESA OPTIMISE SpOC 4 challenge. The task involves using a coordinated fleet of spacecraft to communicate the message "Tomatoes for sale" through lunar occultations.

The spacecraft fleet must reproduce a target signal that represents the message encoded in Morse code.

## 2. Problem Context

Each spacecraft follows a predefined orbit and has an associated phase. The available orbital configurations are divided into three categories:

- Distant Retrograde Orbits (DRO)
- Lyapunov Orbits
- Axial Orbits

The orbital configuration and phase determine when each spacecraft contributes to the communication signal.

By combining the contributions of multiple spacecraft, the system attempts to reconstruct the target Morse-code signal as accurately as possible.

The challenge involves selecting suitable spacecraft configurations and adjusting their phase values to obtain a signal that closely matches the target.

## 3. Optimization Objective

The primary objective is to minimize the number of spacecraft while satisfying the required signal accuracy constraint.

The quality of a candidate solution is evaluated using the Mean Squared Error (MSE).

A solution is considered feasible when:

\[
MSE \leq 0.05
\]

The optimization problem can be expressed conceptually as:

Minimize:

\[
N
\]

Subject to:

\[
MSE \leq 0.05
\]

where:

- \(N\) represents the total number of spacecraft in the fleet.
- \(MSE\) measures the difference between the reconstructed signal and the target signal.

## 4. Constraints

The optimization process must respect the constraints defined by the original challenge, including:

- The available spacecraft orbit databases.
- The permitted spacecraft configurations.
- Phase values within the interval \([0,2\pi]\).
- A maximum of 5 spacecraft assigned to each orbit.
- The official signal reconstruction and fitness evaluation procedure.

The official evaluator determines whether a candidate solution satisfies the required accuracy threshold.

## 5. Main Challenges

Several difficulties make this problem computationally challenging:

- Selecting a suitable combination of spacecraft from a large set of available orbital configurations.
- Finding phase values that produce an accurate reconstruction of the target signal.
- Reducing the fleet size without violating the feasibility constraint.
- Balancing solution quality and computational cost.
- Avoiding solutions that have a low spacecraft count but fail the required MSE threshold.

## 6. Project Goal

The project investigates different search and optimization algorithms to identify an efficient spacecraft fleet.

The main performance criterion is the smallest feasible fleet found during the experiments, rather than simply minimizing MSE.

The best feasible result obtained in the conducted experiments consists of **34 spacecraft**, achieving an MSE of approximately **0.04870849**.

This represents the best feasible result found during the project experiments and does not constitute a mathematical proof of global optimality.