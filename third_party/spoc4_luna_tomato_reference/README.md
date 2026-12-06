
# Computational Supplement

This archive contains the code, data, reported solutions, and figure-generation
scripts for the manuscript on discrete-continuous spacecraft fleet optimization
for lunar occultation broadcasting.

## Contents

- `src/lta_udp.py`: official SpOC 4 problem evaluator, adapted only to locate
  the database files inside this package.
- `src/stage1_sa.py`: variable-size simulated annealing used to construct a
  feasible baseline fleet.
- `src/stage2_sa.py`: fixed-budget simulated annealing with residual-guided
  insertion, MultiSwap, destruction-reconstruction, reheating, and L-BFGS-B
  phase refinement.
- `src/validate_results.py`: deterministic validation of the reported fleets.
- `data/`: the three orbit-family databases required by the evaluator.
- `results/`: reported solutions and the representative compression trajectory.

The reported Stage 1 baseline is `results/baseline_N48.json`. The best reported feasible solution is `results/best_N34.json`.

## Environment

Create the conda environment from the package root:

```bash
conda env create -f environment.yml
conda activate opre-reproduction
```

The reported environment uses Python 3.10.20, NumPy 2.2.6, SciPy 1.15.2,
Heyoka 7.10.1, and Matplotlib 3.10.8.

## Validate the Reported Results

```bash
./scripts/validate.sh
```

The two principal reported results should evaluate as follows under the bundled
official evaluator:

```text
baseline_N48.json: N=48, MSE=0.048339483394834, feasible=True
best_N34.json: N=34, MSE=0.048708487084871, feasible=True
```

The archive also includes the lowest-MSE 37-spacecraft incumbent used in the
analysis and the best 33-spacecraft attempt, which is infeasible under the
threshold of 0.05.

## Rerun the Search

Run Stage 1 with the reported iteration budget:

```bash
python src/stage1_sa.py --iterations 2000000 --output results/stage1_output.json
```

Run one Stage 2 fixed-budget search from the bundled baseline:

```bash
python src/stage2_sa.py \
  --warm-start results/baseline_N48.json \
  --target-budget 34 \
  --iterations 2000000 \
  --output results/stage2_output_N34.json
```

Stage 2 can be invoked successively for decreasing budgets, using the previous
output as the next warm start. Both search stages are stochastic. The optional
`--seed` argument controls a rerun, while the bundled candidate files allow the
reported objective values to be re-evaluated deterministically.

## Data and Provenance

The orbit databases and evaluator originate from the European Space Agency
SpOC 4 Luna Tomato Advertising challenge. See `NOTICE.md` and `data/README.md`
for provenance and usage notes. No external downloads are required after the
conda environment has been created.
