# Cold-start benchmark: Sculta-Pipe vs Blender bpy, no manual

**Status: harness ready, not yet run.** The live run waits for a confirmed model list and run size.
The results section below fills in from `bench/results/cold_start/<tag>/report.md` after the run.

## Question

Agents that have never seen Sculta-Pipe often fall back to Blender `bpy`. One agent spent about 20% more
tokens reading the Sculta manual than it would have spent writing bpy. An outside tester also saw no gain
on props outside the canonical 12-prop benchmark. PR #366 (`feat/error-fix-hints`) makes a failed Pipe eval
end with a verified `; fix: <corrected line>`, so the error output itself teaches the language.

This benchmark asks whether a cold agent does as well with Sculta as with bpy on props it has never seen.
A cold agent has no skill file, no injected spec and only a shell.

**Pass criterion (set before the run):** Sculta's first-try pass rate is at least bpy's, and Sculta's
total tokens are at least 2x lower.

## Design

| | |
|---|---|
| Props | 12 held-out props in [`bench/cold_start_props.py`](../bench/cold_start_props.py): 6 mechanical, 6 organic. None appear in `bench/tasks.py`, `eval_complex_abc.py` or `stress_matrix_100.py`. |
| Freeze | The list was committed with its SHA-256 (`28e750218117aae4e1e65c36eb2e3adaa7d249d7e2fd5a704be7c56d652cb526`, [`bench/cold_start_props.sha256`](../bench/cold_start_props.sha256)) in commit `58b4936`, before any model ran. The runner refuses to start if the hash differs. |
| Arms | **sculta** (cold) and **bpy** (cold). Same system prompt and same prop text. Only the last paragraph differs (verbatim below). |
| Tool | One `bash` tool. Every command runs under macOS `sandbox-exec`, with network denied and writes allowed only in the episode's scratch folder. |
| Models | 3–4 families through OpenRouter, low reasoning effort, temperature 0 (to be confirmed). |
| Binary | `sculta` built from `feat/error-fix-hints` (#366). The runner checks for `; fix:` hints and refuses a binary without them. |
| Grader | [`bench/verify.py`](../bench/verify.py), the same grader as the canonical benchmark. The model must be watertight and manifold, with a positive volume and exactly 1 body. The bbox must be within max(0.08, 3% of the diagonal), Chamfer within 2.5% of the diagonal, volumetric IoU at least 0.80 and normal consistency at least 0.85, all against a Blender-built reference ([`bench/ref_cold_start/`](../bench/ref_cold_start)). |

### What the agent sees

System prompt, both arms:

> You are a coding agent with a `bash` tool. Your working directory is an empty scratch folder. Do the task, then reply DONE.

The user message is the prop text followed by one paragraph per arm.

- **sculta:**
  > Build this with Sculta-Pipe, the scripting language of the `sculta` command-line tool (already on PATH). Write the script to model.sculta and run it with `sculta eval --strict < model.sculta`. The grader exports your result with `sculta eval --strict --out model.glb < model.sculta`. Reply DONE when the model is finished.
- **bpy:**
  > Build this with a headless Blender Python (bpy) script; Blender 5.3 is on PATH as `blender`. Write the script to model.py and run it with `blender --background --factory-startup --python model.py`. The script must export the finished solid to model.glb in the current directory (glTF binary, Z-up: export_yup=False); the grader reads that file. Reply DONE when the model is finished.

Both arms can run `sculta --help`, `sculta spec`, `blender --help`, or anything else in the sandbox. All of that
output counts toward the token total.

### Episode rules

- A **build** is one run of `sculta eval` (logged by a shim on PATH) or one run of `blender --python` (the shim
  saves `model.glb` if that run wrote it). Each build is graded as it happens; the agent does not see the
  grade at that point.
- **First-try pass:** build 1 passes. **Pass within 3:** one of builds 1–3 passes.
- The episode ends at the first passing build, after 3 builds, or at 16 bash calls or 20 model calls. If
  the agent stops before that, it gets one of two messages, as the old harnesses did:
  - after a build that failed: `The grader rejected your latest build: <reasons>`
  - if it has not built anything yet: `Nothing has been built yet` (at most twice)
- **Total tokens** = prompt + completion tokens from OpenRouter's usage, summed over every model call. Help
  and spec reads, tool output and error text are all re-sent as prompt tokens, so they are included. The
  report also counts those parts with tiktoken `o200k_base`: doc-read tokens, error-text tokens and
  tool-output tokens.
- Everything is logged verbatim to `bench/results/cold_start/<tag>/transcripts/<arm>__<model>__<prop>__r<rep>.json`.
  That covers every assistant message, every bash command with its full output, and every build's script,
  stdout, stderr, `; fix:` hints and grade.

### Idiom table

When a first Sculta build fails, the script is checked against a list of foreign idioms. The list covers
OpenSCAD (`cube()`, `difference()`, `$fn`, `center=true`, `translate([..])`, `{ }`, trailing `;`), CadQuery
`Workplane`, Python `import`/`def`/`for`, `bpy.`, method chaining, mesh `+`/`-`, `fillet()`/`chamfer()`,
named colours and `//` comments. Each idiom is counted once per episode. The report also lists every
`unknown function 'X'` name Sculta reported. It records how often a `; fix:` hint appeared and how often the
agent's next build contained the suggested line. This table sets the scope for a later OpenSCAD/CadQuery
dialect front-end.

## The held-out props

| Prop | Category | What it exercises |
|---|---|---|
| `hinge_leaf` | mechanical | plate ∪ X-axis knuckle, pin bore along X, 3-hole pattern |
| `open_end_wrench` | mechanical | coplanar unions of bar + 2 discs, ring hole, slot cut leaving prongs |
| `chain_link_plate` | mechanical | stadium outline, scalloped waist cuts, 2 pin holes |
| `dovetail_slide` | mechanical | trapezoid (undercut) groove along X, holes from groove floor |
| `vent_grille` | mechanical | 5-slot linear pattern + 4 corner holes on a thin plate |
| `pipe_elbow` | mechanical | hollow swept tube along a quarter circle, open perpendicular ends |
| `snowman` | organic | 3-sphere union + cone nose along +X |
| `mushroom` | organic | tapered stem ∪ half-ellipsoid cap |
| `teardrop` | organic | sphere + tangent cone (analytic tangent point) |
| `cactus` | organic | capsule trunk + two L-shaped capsule arms with spherical elbows |
| `rubber_duck` | organic | ellipsoid body + sphere head + flattened ellipsoid beak |
| `curved_horn` | organic | circular section tapering to a point along a quarter-circle path |

### Can Sculta express them? (oracle check)

[`bench/cold_start_oracles.py`](../bench/cold_start_oracles.py) holds one hand-written Sculta-Pipe solution per prop.
They were written after the freeze and are never shown to a model. They are graded with
`--self-test --with-oracles`, so if Sculta loses a prop, the cause is the agent rather than the engine:

| Prop | Oracle IoU | | Prop | Oracle IoU |
|---|---:|---|---|---:|
| hinge_leaf | 1.000 | | snowman | 0.994 |
| open_end_wrench | 1.000 | | mushroom | 0.997 |
| chain_link_plate | 1.000 | | teardrop | 1.000 |
| dovetail_slide | 1.000 | | cactus | 0.986 |
| vent_grille | 1.000 | | rubber_duck | 1.000 |
| pipe_elbow | 0.857 | | curved_horn | 0.947 |

All 12 pass the grader. `pipe_elbow` passes with the least margin, because `tube()` uses few segments by default.

## Running it

```bash
cargo build --release -p sculta-cli    # on a checkout that includes #366
python3 bench/eval_cold_start.py --self-test --with-oracles   # offline, no key, no spend
python3 bench/eval_cold_start.py --plan --models anthropic/claude-haiku-5.5,openai/gpt-6.2-sol,google/gemini-4-hydrogen,qwen/qwen4-max
OPENROUTER_API_KEY=... python3 bench/eval_cold_start.py --run --tag cold_v1 \
  --models anthropic/claude-haiku-5.5,openai/gpt-6.2-sol,google/gemini-4-hydrogen,qwen/qwen4-max \
  --reps 1 --max-cost 25
python3 bench/eval_cold_start.py --report bench/results/cold_start/cold_v1
```

Runs can be resumed: rerun with the same `--tag` and only missing or API-errored episodes run. `--max-cost`
stops new episodes from starting once that much has been spent.

The self-test checks these, without any API calls:
- the frozen hash
- every reference mesh
- the sandbox: network denied, writes outside the scratch folder denied
- scripted episodes: a happy path, an OpenSCAD-idiom first try that passes on build 2, a `; fix:` hint taken
  up, grader feedback after DONE, an agent that never builds, the 3-build cap, and the bpy arm with a broken
  script and then the reference script
- report rendering

## Results

_Not yet run._ This section gets:
- the headline table and the pass-criterion verdict
- mechanical vs organic
- the per-model and per-prop tables, including the props Sculta lost
- the token breakdown
- the idiom frequency table and the bpy failure categories

All of these come from `report.md`.
