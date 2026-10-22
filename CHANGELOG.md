# Changelog

## [Unreleased]

### Added — 2026-10-23 (Phase 1)
- Git repository, `.gitattributes`, project-local `.venv` (Python 3.13.6).
- `requirements.txt` (direct deps) and `requirements-lock.txt` (full freeze); PyTorch cu126.
- `config/default.yaml` and `src/config.py` (validated config, path resolution).
- `src/detection/device.py` — GPU self-test with automatic CPU fallback.
- `src/processing/image_io.py` — content-based image validation and size limits.
- `scripts/check_environment.py`, `scripts/benchmark_training_step.py`.
- Unit tests (27) and real-device smoke tests (4); `pyproject.toml` pytest config.
- `README.md` with installation instructions; `docs/phase1_gpu_benchmark.md`.

### Added — 2026-10-23
- Phase 0 environment audit (`docs/phase0_environment_audit.md`).
- Project-control documents: `PROJECT_PLAN.md`, `PROGRESS.md`, `DECISIONS.md`, `KNOWN_ISSUES.md`, `CHANGELOG.md`.
- `.gitignore` excluding virtual environment, datasets, model weights and outputs.
