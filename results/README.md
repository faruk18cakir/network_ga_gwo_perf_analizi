# Results directory notes

Historical experiment files are retained in this directory for traceability.
They were produced before the December 24, 2026 corrections and must not be
combined with the corrected result set.

The corrected experiment scripts write new outputs to `results/corrected/`.
Those runs use a deterministic Dijkstra-first candidate-path ordering,
separate M/M/1 stability from packet loss, mark goodput undefined for unstable
networks, use comparable method-runtime timing, and build multi-seed summaries
from the correct matrix/seed hierarchy.

Reproducible commands and model assumptions are documented in the root
`README.md`.
