# Package manifest (2026-12-24)

This archive is the current corrected project snapshot, based on the user-uploaded
`QoS_Multipath_Optimization_Corrected(1).zip` and the verified corrections and
analyses completed on 2026-12-24.

## Included

- Python source code in `src/`.
- Experiment, analysis and validation scripts in `scripts/`.
- Automated tests in `tests/`.
- Topology and generated traffic inputs in `data/`.
- Historical results in `results/` (retained for traceability; not to be mixed
  with corrected experiments for statistical inference).
- Corrected experiments and statistical outputs in `results/corrected/`.
- `README.md`, `CHANGELOG_STAGE3.md`, `CORRECTION_AND_RUN_STATUS.md`, and the
  detailed `EXPERIMENTAL_RESULTS_REVIEW_2026-12-24.md`.

## Verified corrected result set

- 8,000 load-sensitivity method records.
- 20,000 GA/GWO five-seed optimizer records.
- 280 load-sensitivity paired statistical comparisons.
- 50 matrix-clustered multi-seed paired statistical comparisons.
- 40 passing tests; `compileall` successful.

## Reproduce analysis from the supplied CSV results

```bash
python scripts/analyze_load_sensitivity_statistics.py
python scripts/analyze_multi_seed_robustness.py
python -m pytest -q
python -m compileall -q src scripts tests
```

To regenerate the full 8,000-record load-sensitivity or 20,000-run multi-seed
experiments, use the corresponding run scripts documented in `README.md`.
Those computational experiments are already included as CSV results in this
archive and do not need to be rerun to inspect or reproduce the statistical
analysis.

## Deliberately excluded

Virtual environments, `.git` metadata, `.pytest_cache`, `__pycache__`, compiled
Python bytecode and the obsolete 1,900-row progress checkpoint are excluded.
