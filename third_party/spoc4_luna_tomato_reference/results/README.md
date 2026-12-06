
# Reported Solutions

- `baseline_N48.json`: reported 48-spacecraft Stage 1 baseline.
- `best_N34.json`: best reported feasible 34-spacecraft fleet.
- `lowest_mse_N37.json`: 37-spacecraft incumbent used in the structural analysis.
- `best_attempt_N33.json`: best reported 33-spacecraft attempt; infeasible.
- `trajectory/`: representative solutions along the compression trajectory from
  48 to 34 spacecraft.

The trajectory moves directly from 36 to 34 spacecraft through a MultiSwap
compression move, so a 35-spacecraft state was not visited and `N35.json` does
not exist. Every JSON file uses the official challenge decision vector format.
