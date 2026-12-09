# Sculta Benchmarks & Verification Suite

Independent geometric verification, LLM benchmark harnesses, and archived evaluation logs for Sculta.

## Requirements

- Python 3.10+ with `trimesh`, `scipy`, `numpy`, `tiktoken` (and `matplotlib` for chart generation).
- Compiled Sculta binaries (`cargo build --release`).
- Optional: local Blender executable for `bpy` comparison / `.blend` import checks. Set `BLENDER_BIN=/path/to/blender` if `blender` is not on `PATH`.
- Optional: `OPENROUTER_API_KEY` for running LLM evaluation matrices (`eval_baseline.py`, `eval_ablation.py`, `eval_matrix.py`).

## Key Scripts

| Script | Purpose |
|---|---|
| `verify.py` | Independent mesh verifier (`trimesh` + `scipy` Chamfer, Hausdorff-99, Generalized Winding Number IoU, watertight/non-manifold checks, 16-layer slicing, Blender import check). |
| `tasks.py` | Canonical 12-task exact-dimension benchmark definitions and Blender reference generators (`ref_meshes/*.glb`). |
| `gate_verify.py` | End-to-end automated verification gate across all 12 canonical geometries, MCP token budget, binary footprint, and fuzz suite. |
| `verify_tier1_parity.py` | Parity checks for deformers, curves, LSCM UV packing, QEM decimation, and Surface Nets remeshing against Blender. |
| `eval_baseline.py` / `eval_ablation.py` / `eval_matrix.py` | Multi-model LLM evaluation harnesses (`bpy` vs `Sculta-Pipe` / `Sculta-DSL`). |
| `csg_bench.py` | CSG wall-time benchmark over `bench/csg/*.sculta` (multi-hole plates, sequential milling cuts, boss unions, an agent-style bracket); median of `--reps` runs, every part checked for `WT=ok NM=0 B=0`, optional `--baseline <sculta binary>` comparison of time and per-part genus/volume. |
| `csg_parity.py` | Result parity of two `sculta` binaries over every script corpus in the repository (`bench/csg`, `tests/e2e/fixtures`, `examples`, the stress matrices): status, WT/NM/B, genus, volume and bbox per part, plus `.glb` determinism. |

Run scripts directly from the repository root (e.g. `python3 bench/gate_verify.py`).

## CSG Booleans: Before / After

Localized booleans plus the incremental self-intersection certificate (see [`docs/explanation/architecture.md`](../docs/explanation/architecture.md#localized-booleans-on-a-growing-part)), measured with `python3 bench/csg_bench.py --baseline <main build> --reps 7` on a 4-core Linux container; median wall time of `sculta eval --strict`. Raw numbers: [`results/csg_bench_localized.json`](results/csg_bench_localized.json).

| workload | faces | volume | this branch (ms) | main (ms) | speed-up |
|---|---|---|---|---|---|
| bracket_agent | 3428 | 71038.1 | 137.7 | 171.2 | 1.2x |
| chain40_holes | 5948 | 91.006 | 129.2 | 346.4 | 2.7x |
| flange72_batch | 10702 | 60.783 | 368.9 | 474.4 | 1.3x |
| mill_slots_bores | 1874 | 103.503 | 31.8 | 105.2 | 3.3x |
| plate100_batch | 14574 | 46.488 | 307.6 | 1473.8 | 4.8x |
| plate20_batch | 2814 | 29.298 | 40.0 | 50.0 | 1.2x |
| seq24_bosses_union | 3264 | 35.057 | 51.4 | 203.4 | 4.0x |
| seq30_holes | 4466 | 29.326 | 96.2 | 601.9 | 6.3x |

**Total:** 3426.3 ms -> 1162.9 ms (2.9x)

Every workload gives the same genus and volume as `main`, and `bench/csg_parity.py` matches `main` on all 172 scripts in the repository. The batch workloads (`plate20`, `flange72`, `bracket`) start from a few-face primitive, so most of their time is the subdivision and cleanup pipeline itself rather than re-processing an already large part.

## Archived Optimization Scripts & Results

- `results/` stores the raw JSON/JSONL trial logs referenced by [`docs/EXTENDED_BENCHMARK_REPORT.md`](../docs/EXTENDED_BENCHMARK_REPORT.md) and the archived reports in `docs/`.
- `colab_autoresearch.py`, `colab_autoresearch_w2.py`, `colab_autoresearch_w3.py`, and [`notebooks/sculta_autoresearch_colab.ipynb`](../notebooks/sculta_autoresearch_colab.ipynb) are **historical optimization scripts** written against earlier intermediate commits (their embedded source patches have already been integrated into `crates/sculta-core` and are not intended to be re-applied on `main`).
