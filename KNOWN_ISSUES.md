# Known Issues and Risks

| ID | Issue | Impact | Status | Mitigation |
|---|---|---|---|---|
| KI-001 | Bare `python` command resolves to a broken Microsoft Store alias | Commands fail | Open | Use `py -3.13` or `.venv\Scripts\python.exe`. Optionally disable the alias in Settings → Apps → Advanced app settings → App execution aliases (your choice). |
| KI-002 | MX230 is Pascal (sm_61), 2 GB VRAM; current PyTorch CUDA support unverified | GPU training may be impossible or very slow | Open | Verify after install (D-003); fall back to CPU with a reduced training scale. |
| KI-003 | MX230 idles at 73 °C | Thermal throttling during long training | Open | Short training runs, laptop on a hard surface/cooler, monitor with `nvidia-smi`. |
| KI-004 | Drive C: has only 20.3 GB free | pip cache / temp files could fill C: | Open | Set `PIP_CACHE_DIR` to G: for installs; keep data on G:. |
| KI-005 | RDD2022 has no Pakistani images | Cannot claim validated performance on Pakistani roads | Open (inherent) | State in UI/report; optional separate evaluation on properly sourced local photos. |
| KI-006 | Official RDD2022 test sets are unlabelled | Cannot use them for metrics | Open (inherent) | Carve test split from labelled train data. |
| KI-007 | Ultralytics is AGPL-3.0 | Restricts closed-source commercial use | Open | Documented (D-005). |
| KI-008 | Project title not yet approved by instructor | Paperwork mismatch | Open | **Get instructor approval before submitting revised paperwork.** |
