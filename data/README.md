# Data

`synthetic/` holds generated telemetry CSVs (not committed to git):

- `normal_train.csv` — normal flight only, for training the autoencoder
- `normal_val.csv` — held-out normal flight, for threshold selection
- `attack_eval.csv` — normal + injected attacks with per-timestep labels, for evaluation only

Regenerate with: `python -m aegis_uav.sim.telemetry_generator`
