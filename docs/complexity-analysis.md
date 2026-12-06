# Complexity Analysis of the Final Solution

## 1. Introduction

This document analyzes the time and space complexity of evaluating the final solution obtained in the Luna Tomato Advertising project.

The final feasible solution uses **34 spacecraft** and achieves an official Mean Squared Error (MSE) of **0.04870848708487085**, satisfying the required constraint:

\[
MSE \leq 0.05
\]

The analysis focuses on the chromosome representation, occultation matrix construction, signal reconstruction, and fitness evaluation.

It describes the computational cost of evaluating the final solution, not the total optimization process used to discover it.

## 2. Solution Dimensions

The chromosome has a total dimension of 4,674:

- 779 orbit-selection values.
- 3,895 phase values.

Therefore:

\[
D = 779 + 3895 = 4674
\]

The problem contains:

- 188 DRO orbits.
- 291 Lyapunov orbits.
- 300 Axial orbits.
- Maximum of 5 spacecraft per orbit.

The time vector contains:

\[
T = 2710
\]

time samples.

## 3. Occultation Matrix

The `_build_occultation_matrix()` function constructs a dense matrix representing the occultation signals.

Its dimensions are determined by the number of time samples and the maximum number of basis functions:

\[
A \in \mathbb{R}^{2710 \times 6850}
\]

The number of columns is calculated as:

\[
5(188 \cdot 1 + 291 \cdot 2 + 300 \cdot 2)
= 6850
\]

Each DRO spacecraft contributes one basis function, while each Lyapunov and Axial spacecraft contributes two.

Although the final solution contains only 34 spacecraft, the implementation allocates the full matrix with 6,850 columns. Consequently, the matrix allocation and subsequent dense matrix multiplication depend on the maximum matrix dimensions, not only on the number of selected spacecraft.

### Time Complexity

Initializing the dense matrix requires:

\[
O(T \cdot W)
\]

where \(W=6850\) is the maximum number of basis functions.

Filling the matrix requires processing the selected spacecraft and generating their occultation signals across the time samples:

\[
O(T \cdot C)
\]

where \(C=34\) is the number of selected spacecraft. The exact number of generated columns depends on the orbit types.

Therefore, the matrix construction complexity is:

\[
O(TW + TC + N)
\]

where \(N=779\) is the number of available orbits.

### Space Complexity

The matrix contains:

\[
2710 \times 6850 = 18,563,500
\]

elements.

Using NumPy's default `float64` representation, each element occupies 8 bytes:

\[
18,563,500 \times 8
= 148,508,000 \text{ bytes}
\]

This corresponds to approximately **141.63 MiB**.

Therefore, the matrix requires:

\[
O(TW)
\]

space.

## 4. Signal Reconstruction and Fitness Evaluation

After constructing the occultation matrix, the implementation reconstructs the signal using:

\[
R = A \cdot \mathbf{1}
\]

where \(\mathbf{1}\) is a vector of ones with length 6,850.

Because the matrix is dense, matrix-vector multiplication requires:

\[
O(TW)
\]

time.

The reconstructed signal is then clipped to the interval \([0,1]\), and its Mean Squared Error is calculated:

\[
MSE = \frac{1}{T}
\sum_{i=1}^{T}(R_i-S_i)^2
\]

where \(S\) represents the target signal.

Clipping, subtraction, squaring, and calculating the mean each require linear processing of the time samples:

\[
O(T)
\]

The final objective calculation also requires summing the orbit-selection values, which takes:

\[
O(N)
\]

time.

## 5. Overall Time Complexity

Combining the operations performed by the `fitness()` function gives:

\[
O(D + N + TW + TC + TW)
\]

Simplifying:

\[
\boxed{O(D + N + TW + TC)}
\]

Since the maximum matrix width \(W\) is greater than or equal to the number of generated columns, the dominant term is:

\[
\boxed{O(TW)}
\]

For the current problem dimensions:

\[
T=2710,\qquad W=6850
\]

Thus, the dominant computational work is associated with initializing and processing the dense occultation matrix.

This complexity describes one evaluation of the final solution. It does not include the number of evaluations performed during the optimization experiments.

## 6. Overall Space Complexity

The main memory requirements are:

- Chromosome representation: \(O(D)\).
- Orbit selections and phase data: \(O(D)\).
- Occultation matrix: \(O(TW)\).
- Reconstructed signal and temporary arrays: \(O(T)\).

Therefore:

\[
\boxed{O(D + TW)}
\]

The dominant memory requirement is the dense occultation matrix.

For the current dimensions, the matrix alone occupies approximately **141.63 MiB**.

The complete peak memory usage may be higher because NumPy also creates temporary arrays during signal construction, reconstruction, and MSE calculation.

## 7. Final Complexity Summary

| Component | Time Complexity | Space Complexity |
|---|---|---|
| Chromosome decoding | \(O(D)\) | \(O(D)\) |
| Matrix construction | \(O(TW+TC+N)\) | \(O(TW)\) |
| Signal reconstruction | \(O(TW)\) | \(O(T)\) additional |
| MSE calculation | \(O(T)\) | \(O(T)\) additional |
| Objective calculation | \(O(N)\) | \(O(1)\) additional |

The overall complexities are:

**Time Complexity:**

\[
\boxed{O(TW)}
\]

**Space Complexity:**

\[
\boxed{O(D+TW)}
\]

For this implementation, the dense occultation matrix is the dominant factor in both time and memory consumption.

## 8. Conclusion

The final solution successfully satisfies the required MSE threshold using 34 spacecraft, with an MSE of approximately 0.04870849.

The complexity analysis shows that the main computational cost does not come from storing the final chromosome, but from constructing and processing the dense occultation matrix.

With 2,710 time samples and 6,850 matrix columns, the matrix contains 18,563,500 elements and requires approximately 141.63 MiB of memory when stored as `float64`.

The resulting time and space complexities for evaluating the final solution are \(O(TW)\) and \(O(D+TW)\), respectively.

These results describe the current implementation and its evaluation process; they do not constitute a proof of global optimality or an analysis of the total runtime of the optimization search.