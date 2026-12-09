# Benchmarks: reproducing the size, token and speed claims

The README, `AGENTS.md`, `SKILL.md` and `llms.txt` quote binary sizes, token counts and latencies. People outside the project disputed several of them. This page explains how each number is measured, gives one command to re-measure them on your machine, and shows what that command found. Where a claim did not hold, the docs now give the measured number and link here.

- **Script:** [`bench/reproduce.py`](../bench/reproduce.py), with the wrapper [`bench/reproduce.sh`](../bench/reproduce.sh)
- **Committed inputs:** [`bench/reproduce/inputs/`](../bench/reproduce/inputs/)
- **Committed result:** [`bench/results/reproduce/macos-arm64.json`](../bench/results/reproduce/macos-arm64.json)
- **Runs on GitHub-hosted machines:** the manual [Reproducible benchmarks](../.github/workflows/benchmarks.yml) workflow

## Run it

```bash
git clone https://github.com/wrong-nebula/sculta.git
cd sculta
bench/reproduce.sh
```

`bench/reproduce.sh` creates `target/bench-venv`, installs the pinned Python dependency there (`tiktoken==0.11.0`, from [`bench/reproduce/requirements.txt`](../bench/reproduce/requirements.txt)), and runs `bench/reproduce.py`. Arguments are passed through, so `bench/reproduce.sh --help` lists the options. On Windows, run `pip install -r bench/reproduce/requirements.txt` and then `python bench/reproduce.py`.

You need:

- Rust through rustup. The wasm row also needs `rustup target add wasm32-unknown-unknown`, or pass `--skip-wasm-build`.
- Python 3.9 or newer.
- Node 18+ and npm, for the WASM MCP server and the published-package rows. Pass `--npm-version none` to skip the download.

The script does the following, in order:

1. Builds from source with `cargo build --locked --release`, `cargo build --locked --profile static-release -p sculta-cli -p sculta-mcp`, the `perf_bench` example, and `sculta-wasm` for `wasm32-unknown-unknown`.
2. Downloads the published package with `npm pack sculta-3d@0.4.6` into `target/bench-reproduce/npm/` and records its `integrity` hash.
3. Measures sizes, tokens, PNG sizes, peak memory and timings.
4. Writes `bench/results/reproduce/<os>-<arch>.json` and prints a claims table.

It downloads three things: crates through cargo, the npm tarball, and the `o200k_base` BPE file that tiktoken fetches on first use. It sends nothing anywhere. The default run takes a few minutes after the build.

## What is measured, and how

| Area | What the script does |
|---|---|
| **Native size** | Raw bytes of `target/release/sculta` and `target/static-release/sculta` (and `sculta-mcp`). It also records MiB, `gzip -9` size and SHA-256. "MB" in the docs means 10⁶ bytes. |
| **WASM size** | Raw bytes of three files: the committed `wasm/sculta.wasm`, the `wasm/sculta.wasm` inside the published npm tarball, and a fresh `wasm-release` build. The fresh build goes through `wasm-opt -Oz` only if `wasm-opt` is on `PATH`, and the JSON records whether it did. |
| **MCP tokens** | Starts the server and sends `initialize` and then `tools/list`. It counts `o200k_base` tokens of the exact response line the server writes, JSON-RPC envelope included. It also records the `tools` array re-serialised compact, key-sorted, and with Python's default `json.dumps` separators. The last is the method in [`bench/gate_verify.py`](../bench/gate_verify.py). It does this for the native server, for `bin/sculta-mcp.mjs` with the committed WASM, and for the npm package's server. |
| **Spec tokens** | `o200k_base` tokens of `sculta spec` stdout, plus each `--topic`. |
| **Diagnostic tokens** | Tokens of stdout from the `AGENTS.md` section 2 command, run verbatim on [`flange.sculta`](../bench/reproduce/inputs/flange.sculta). Also tokens of the first MCP `eval` response for the same script. |
| **PNG size** | `sculta render` (512 px, `quad`) on the flange and the 12 canonical inputs. |
| **Peak memory** | `ru_maxrss` of one child process from `wait4`. POSIX only; Windows reports `null`. |
| **CLI latency** | Wall-clock from spawn to exit, timed in Python. Each case has 3 untimed warmups and then 30 timed runs, and the JSON reports median, p90, min and max. On POSIX it also records the child's CPU time (user + sys). The engine is single-threaded for these inputs, so CPU time is less sensitive to other load than wall-clock. The cases are `--version` (a process-start floor), eval only, eval + `.glb`, `sculta render`, the full `AGENTS.md` command, and each of the 12 canonical scripts with `.glb` export. |
| **MCP latency** | One long-lived `sculta-mcp` session. It records the round trip and the server-reported time of `eval` and of `export` to a 512 px PNG. |
| **In-process latency** | Runs the repo's existing [`perf_bench`](../crates/sculta-core/examples/perf_bench.rs) example 5 times and takes the median of its own medians for `render_512px`, `TOTAL SUITE SCORE`, `flange_batch_5h` and `write_glb`. The README's 2.81 ms, 15.25 ms and 3.9 ms figures came from this example. |
| **Fused call** | One MCP `eval` with `out: [glb, stl, svg, png]`. The script checks that all four files were written. |

The 12 canonical inputs are the `CANONICAL_PIPE_SCRIPTS` from [`bench/gate_verify.py`](../bench/gate_verify.py), copied byte for byte into `bench/reproduce/inputs/canonical_*.sculta`.

**Pass rules:**

- `approx`: the measurement is within ±10% of the claim. Used for sizes and token counts.
- `le`: the measurement is at or below the number. Used for budgets.
- `le_approx`: the measurement is at or below the claim + 10%. Used for speed, where being faster does not contradict the claim.
- `range`: every sample falls inside the claimed range.

A speed claim is marked **INCONCLUSIVE** when the 1-minute load average went above the CPU count during timing, or the machine had under 10% idle CPU just before or after it.

## Results

Run on 2026-12-09:

- **Machine:** Apple M1 (8 cores), macOS 15 (Darwin 24.6.0)
- **Tools:** rustc 1.100.1, Node 22.22.1, npm 10.9.4, Python 3.13.1, tiktoken 0.11.0
- **Source:** binaries built from `ef4024e` (`origin/main`). The working tree had this change's doc edits but no source changes, so the JSON says `git_dirty_tracked_files: true`. The benchmark script itself was added in the following commit.
- **Package:** `sculta-3d@0.4.6` (`sha512-RX7CRVzm…BETw==`)

Full data: [`bench/results/reproduce/macos-arm64.json`](../bench/results/reproduce/macos-arm64.json).

### Sizes and tokens (deterministic)

Line numbers in the "Where" columns refer to the docs at `ef4024e`, before this change.

| Claim (before this change) | Where it appeared | Measured | Verdict | Docs now say |
|---|---|---:|---|---|
| ~1.7 MB native | README.md:3, :47, AGENTS.md:3, SKILL.md:3, :8, llms.txt:3, docs/agent-setup.md | `cargo build --release`: **3.40 MB** (3.24 MiB; 1.43 MB gzipped) | **FAIL** | ~3.4 MB |
| ~1.7–1.8 MB stripped native | README.md:16, llms.txt:29, CONTRIBUTING.md:27, ROADMAP.md:11 | `static-release` (LTO, stripped): **2.49 MB** (2.37 MiB; 1.27 MB gzipped) | **FAIL** | ~2.5 MB |
| ~0.8 MB WASM (~0.8–0.99 MB in README.md:16) | README.md:3, :16, :140, AGENTS.md:3, SKILL.md:3, :8, llms.txt:3, package.json | committed `wasm/sculta.wasm`: **1.46 MB** (0.54 MB gzipped). npm `sculta-3d@0.4.6`: **1.30 MB** (0.53 MB gzipped). Fresh build without `wasm-opt`: 1.51 MB | **FAIL** | ~1.3–1.5 MB |
| MCP tools: 900 `o200k` tokens | README.md:18, :91, SKILL.md:28 | native `tools/list` response: **1,064**. `tools` array alone: 1,048. `gate_verify.py` method: 1,149 | **FAIL** | ~1,060 |
| MCP tools: 721 / 723 tokens | llms.txt:16, :82, docs/how-to/connect-ai-agents.md:7, docs/explanation/architecture.md:80, docs/explanation/why-sculta.md:39, CONTRIBUTING.md:28 | 1,064 | **FAIL** | ~1,060 |
| MCP tools under the `< 800` budget | docs/reference/apis.md:13, docs/agent-setup.md:3, docs/explanation/architecture.md:35, CONTRIBUTING.md:28 | 1,064 | **FAIL** (over budget) | Target kept; docs state it is exceeded |
| MCP tools ~1,000 tokens | AGENTS.md:9, bin/sculta-mcp.mjs:3 | 1,064 | PASS (+6%) | ~1,060 |
| Native = WASM | README.md:18, SKILL.md:28 | Same 4 tools. Token counts: WASM in the repo 1,052, npm 0.4.6 1,024, native 1,064 | **FAIL** on token equality | Removed from README; SKILL says "tool parity" |
| `sculta spec` ~485 tokens | README.md:106, AGENTS.md:45, SKILL.md:37, llms.txt:32 | **636** (1,636 bytes) | **FAIL** | ~640 |
| Flange diagnostic ~85 tokens | AGENTS.md:63 | **182**. The sample printed in `AGENTS.md` was itself 186 tokens. | **FAIL** | ~180, with the sample updated to current output |
| MCP `eval` ~100-token diff | llms.txt:84 | **182** for the flange | **FAIL** | ~180 |
| PNG ~20–75 KB | README.md:27, AGENTS.md:36 | **16.1–129.0 KB** over 13 inputs. `chess_pawn` 129 KB, `pedestal_bowl` 120 KB, `table_frame` 16 KB | **FAIL** | ~15–130 KB |
| Peak RSS ~6–14 MB (6.1 MB macOS) | README.md:17, :140 | eval + `.glb`: **8.1 MB**. Full `AGENTS.md` command: **9.1 MB**. An earlier run on the same machine gave 6.4 and 9.4 MB. | PASS | ~6–10 MB macOS arm64 |
| Fused `eval(out=[...])` in 1 call | AGENTS.md:101, README.md:18 | One call wrote `.glb`, `.stl`, `.svg` and `.png` | PASS | unchanged |

### Speed

**No speed claim could be confirmed or refuted on this run.** Other jobs saturated the machine for the whole run: the 1-minute load average was 46–56 on 8 cores, and idle CPU was 0–0.2% before and after timing. An earlier run that day, at load 58–83, gave numbers of the same order. On Apple Silicon a saturated machine also pushes work onto efficiency cores, so CPU time is inflated too. Every speed verdict below is INCONCLUSIVE. The numbers are recorded so a quiet-machine or CI run can be compared against them.

| Claim | Where | Median wall (p90) | Min wall | Median CPU |
|---|---|---:|---:|---:|
| 512 px 4-view render ~2.81 ms, in-process (`perf_bench`) | README.md:27, :274, AGENTS.md:36, :104, SKILL.md:32 | 24.9 ms (76.2) | 7.2 ms | — |
| Render ~4 ms, MCP `export` .png, server-reported | docs/agent-setup.md:22 | 3.7 ms (6.3) | 2.65 ms | — |
| 8-model suite 15.25 ms, in-process (`perf_bench`) | README.md:13, :273 | 156.1 ms (308.4) | 41.5 ms | — |
| Batch flange 3.9 ms, in-process (`perf_bench`) | README.md:13 | 23.5 ms (86.1) | 13.4 ms | — |
| CLI eval + `.glb` ~16.9 ms ("cold start") | llms.txt:3 | 21.0 ms (25.6) | 15.6 ms | 15.6 ms |
| `AGENTS.md` CLI example ~15 ms | AGENTS.md:49 | 37.4 ms (124.3) | 20.9 ms | 22.2 ms |
| 12 canonical meshes + `.glb` 61.2 ms total | README.md:258 | 232.1 ms (sum of medians) | — | 108.1 ms |
| Each canonical script ~5–17 ms | SKILL.md:8 | 10.9–45.9 ms | — | 5.9–17.5 ms |
| `sculta render` CLI ~2.8 ms | README.md:110 | 27.7 ms (39.0) | 21.4 ms | 20.9 ms |

`perf_bench` medians are taken over 5 runs, and each run's own figure is already a median. The CPU column is the child process's user + sys time, POSIX only. For reference, `sculta --version` alone took 8.4 ms median and 5.0 ms minimum wall time, with 2.7 ms minimum CPU. The published WASM CLI (`node …/sculta.mjs eval --out x.glb`) took about 1.9 s median, which is mostly Node start-up and WASM compilation under this load. The earlier run measured 0.65 s.

Even on this run, two things are clear, and the docs now reflect them:

- **`sculta render --out preview.png script.sculta` "~2.8 ms" (README.md:110) mislabels the measurement.** The 2.81 ms figure is the in-process `render_quad_png_bytes` call in `perf_bench`. The CLI command also starts a process, parses and evaluates the script, and writes the file. Its fastest CPU time in 30 runs was 14.3 ms, and 13.5 ms in the earlier run. The number was removed from that line, and the other render mentions now say "in-process".
- **The README headline row "Cold-Start Eval + GLB Export: 15.3 ms" was not a cold-start number.** It is `perf_bench`'s in-process sum of eight pipeline medians, compared against Blender's cold-start 1,306.8 ms. The row is now labelled "in-process" and marked as not re-verified.

The other speed figures are unchanged in the docs and link here. To settle them, run `bench/reproduce.sh` on an idle machine, or start the GitHub workflow below and compare.

## Not reproduced by this script

| Claim | Where | Why not |
|---|---|---|
| "`6.0 -> 1.0` median MCP turns (100 scenes)" | AGENTS.md:101, README.md:268 | No LLM produced this. It comes from [`bench/stress_matrix_100.py`](../bench/stress_matrix_100.py), which counts calls in hand-written sequences: one `eval` plus one `export` per format, against one fused `eval(out=[...])`. It is a property of the API's shape, not of agent behaviour. This script checks only the mechanical part (`fused_one_call` above). In draft PR #367, real cold agents with no skill file needed a median of 3 calls before their first build. |
| Completion tokens 3.49× fewer, pass rates, median code tokens 115 vs 644, IoU | README.md:14–15, Benchmarks §1–3 | LLM evaluations (`bench/eval_*.py` through OpenRouter). They are not deterministic. Raw logs are in `bench/results/`. Draft PR #367 measured cold agents with no skill file or injected spec at 2.2× bpy's tokens (FAIL on its own token criterion). |
| Blender 953 MB / 1,306.8 ms / 223 MB, and the ×-factors derived from them | README.md:9–17 | Needs a Blender 5.3 install. This script measures only Sculta's side. The size ×-factor was recomputed from the measured Sculta sizes (~280×–380×). |
| ~1.3 MB static `musl` Linux binary; `< 5 MB` `FROM scratch` image | README.md:140, :29 | Needs a musl target or Docker. Given the 2.5 MB `static-release` build on macOS, treat the 1.3 MB figure as unverified. |
| 11,000 fuzz ops in 2.46 s | README.md:259 | Test-suite timing, not covered. |
| 100-scene token totals and per-edit medians (82,510 / 166 / 110 tokens) | README.md:269–272 | Needs a second "before" build and `trimesh`; see `bench/stress_matrix_100.py`. |
| Linux and Windows sizes | — | Not run locally. Use the workflow below. |

## Other findings

- **The committed `wasm/sculta.wasm` is older than the Rust source.** Its spec text differs: `bin/sculta.mjs spec` gives 627 tokens against 636 from the native `sculta spec`. As a result, the WASM `tools/list` is 12 tokens shorter than the native one. The npm 0.4.6 WASM is a different, older binary again (1.30 MB, 1,024 tokens). Rebuilding with `npm run build:wasm` before a release would restore token parity.
- **The token count depends on how you serialise it.** The same four tool schemas count 1,048 tokens as compact JSON and 1,149 with Python's default `json.dumps` separators, which is what `bench/gate_verify.py` counts. This script reports the exact response bytes as primary. `bench/gate_verify.py` still asserts `< 800`, so it would fail on current `main`.
- **Draft PR #319 is affected too.** Its binary-size report uses targets of 1.8 MB native and 800 KiB WASM, so it would warn on every artifact. Its native targets also point at the old `forma` binary names.

## Run on GitHub-hosted machines

[`.github/workflows/benchmarks.yml`](../.github/workflows/benchmarks.yml) runs the same script on `ubuntu-latest`, `macos-latest` and `windows-latest`. It runs only when started by hand, never on pull requests. Open **Actions → Reproducible benchmarks → Run workflow**. Each job uploads its results JSON as an artifact and writes the claims table to the job summary. Hosted runners are shared VMs, so treat their timings as one more data point, not as a lab measurement. Windows has no `wait4`, so peak memory and CPU time come out `null` there.

## Caveats

- **Sizes depend on the platform and toolchain.** The committed numbers are macOS arm64 with rustc 1.100.1. Linux and Windows binaries will differ; the workflow measures them.
- **Token counts are `o200k_base` only**, the tokenizer of OpenAI's GPT-4o family. Other model families tokenize differently, and the absolute counts will differ.
- **Wall-clock timings include about a millisecond of Python `subprocess` overhead per run.** They also depend heavily on machine load, as this run shows. Compare medians and minima only between runs on the same machine.
- **CLI cases reuse warm OS file caches** after the warmup runs. "Cold start" here means a new process, not a cold disk.
- **`git_commit` in the JSON is the commit the binaries were built from.** The script file in your checkout is what produced the result, so check `bench/reproduce.py` into the same commit before sharing a result.
