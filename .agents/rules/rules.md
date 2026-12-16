---
trigger: always_on
---

Activate the project environment with `conda activate artic_lake_env` before
running Python. See README.md for setup. Run `python -m pytest -q` after changes.

Keep model selection on validation data. Use the held-out test interval only
after selection. Preserve asset order in caches and document any change to the
window boundaries, units or cache format in docs/pipeline_and_backtest.md.
