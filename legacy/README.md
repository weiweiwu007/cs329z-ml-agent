# Legacy: V1 to V3 (reference only)

Code, tests, scripts, configs and documents of the three hand-designed A-D studies
(2026-10-30 to 2026-11-24). Moved here on 2026-12-04 when the project was redesigned around the
self-improving agent in `src/rsi_ml/rsi/`. Nothing here is imported by the current code.

To run any of it again, copy `legacy/src/rsi_ml/*.py` back into `src/rsi_ml/`, and `legacy/tests`,
`legacy/scripts` and `legacy/configs` back to the project root. The trainers these studies used
(`src/rsi_ml/tasks/`, `worker.py`, `prepare.py`, `data.py`, `schemas.py`, `storage.py`) are still
in place and are shared with the current code.

Results of these studies are in `archive/`.
