# Cold-start benchmark: Sculta-Pipe vs Blender bpy, no manual

**Status: run `cold_v1_claude` is complete (Claude Haiku/Sonnet/Opus 5.5 via Claude Code, 72 of 72
episodes valid). Verdict: FAIL.** Sculta matched bpy on first-try pass (78% vs 75%), but it used 2.2× bpy's
tokens instead of half. The raw report is at `bench/results/cold_start/cold_v1_claude/report.md`, and the
transcripts are next to it.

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
| Tool | One `bash` tool. Every command runs under macOS `sandbox-exec`. Network is denied. Writes are allowed only in the episode's scratch folder and `/tmp`. Nothing under `/Users` can be read: not the repo, its docs, the skill file or the specs. The same holds for the system temp folder, other episodes and the grader's logs. The agent runs a private copy of the `sculta` binary. |
| Models | The run used Claude Haiku 5.5, Sonnet 5.5 and Opus 5.5 through the local Claude Code login (`--backend claude-code`), at each model's default effort. The OpenRouter account had no credits left, so the 3–4 families originally planned were not run. That backend is still in the harness (`--backend openrouter`). |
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

- A **build** is a bash call that runs the deliverable the prompt names:
  - Sculta: `sculta eval` on `model.sculta`, either as a path or as stdin equal to `model.sculta`.
  - bpy: `blender --python model.py`, or any Blender run that writes `model.glb`.

  Exploratory runs cost tokens but are not builds, in both arms. That covers `--help`, scratch files and
  `--python-expr` probes. If one bash call runs the deliverable twice (for example `eval`, then `eval --out`),
  it counts as one build, and the last run in that call is graded. A shim on PATH logs every run. Each build
  is graded as it happens, and the agent does not see that grade.
- **First-try pass:** build 1 passes. **Pass within 3:** one of builds 1–3 passes.
- The episode ends at the first passing build, after 3 builds, or at 16 bash calls or 20 model calls. If
  the agent stops before that, it gets one of two messages, as the old harnesses did:
  - after a build that failed: `The grader rejected your latest build: <reasons>`
  - if it has not built anything yet: `Nothing has been built yet` (at most twice)
- **Total tokens** = prompt + completion tokens summed over every model call. Help and spec reads, tool
  output and error text are all re-sent as prompt tokens, so they are included. The report also counts those
  parts with tiktoken `o200k_base`: doc-read tokens, error-text tokens and tool-output tokens.
  - Prompt tokens for Claude Code are input + cache-creation + cache-read input.
  - Claude Code's stream gives each message's usage as of `message_start`, so its `output_tokens` is a 1–20
    token stub. Its thinking arrives as an empty block with only a signature. Completion is therefore the
    visible output (text plus tool input, counted with o200k), and hidden thinking is not counted.
- Everything is logged verbatim to `bench/results/cold_start/<tag>/transcripts/<arm>__<model>__<prop>__r<rep>.json`.
  That covers every assistant message, every bash command with its full output, and every build's script,
  stdout, stderr, `; fix:` hints and grade.

### Claude Code backend

Each episode is a headless `claude -p` session with these settings:
- `--tools Bash`
- `--system-prompt` set to the one-line prompt above
- `--setting-sources project`, so no user settings, hooks or plugins are loaded
- `--strict-mcp-config`, so no MCP servers are loaded
- `--max-turns 20`
- a working directory in a temp folder outside the repo

Three hooks run each episode:
- **PreToolUse** wraps every Bash command in the sandbox.
- **PostToolUse** grades builds. It ends the session at the first passing build, after 3 builds, or at 16
  bash calls.
- **Stop** sends the same grader feedback and "nothing built yet" messages as the OpenRouter loop.

The hook is a launcher inside the hidden episode folder. Claude Code prints a blocking hook's command, and in
a smoke run an agent followed that path into the repo, before reads were locked down.

Claude Code re-sends a fixed prompt on every call: its system scaffolding plus the Bash tool schema. This
was measured once per model at about 2.4–2.6k tokens (`meta.json` → `overhead`). It is the same for both
arms. It inflates both totals equally, which pushes the bpy/Sculta ratio toward 1. So the report also gives
**task tokens**: the total minus calls × overhead.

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

Run `cold_v1_claude`, 2026-12-09:
- 3 models (Claude Haiku, Sonnet and Opus 5.5) × 12 props × 2 arms × 1 rep = 72 episodes, all valid.
- Claude Code backend.
- `sculta` 0.4.6 built from the `feat/error-fix-hints` branch (#366), so `; fix:` hints are on.
- 20 episodes were rerun after the host overloaded. A timeout voids the episode; it is not scored as a
  failure. See [Run notes](#run-notes).

The tables below are copied from `report.md`.

### Headline

| Arm | Episodes | First-try pass | Pass within 3 | Total tokens | Median tokens/episode | Mean tokens/episode | Read docs |
|---|---:|---:|---:|---:|---:|---:|---:|
| Sculta | 36 | 28/36 (78%) | 34/36 (94%) | 867,954 | 22,125 | 24,110 | 36/36 |
| bpy | 36 | 27/36 (75%) | 32/36 (89%) | 401,849 | 4,019 | 11,162 | 0/36 |

**Pass criterion: FAIL.**
- **First try (met, but within noise):** 78% vs 75% is a difference of one episode out of 36.
- **Tokens (not met by a wide margin):** Sculta spent 2.2× bpy's tokens, where the criterion asked for half.
  The fixed Claude Code prompt (about 2.5k tokens per call, the same for both arms) pushes that ratio toward
  1. Removing it gives task tokens of 504,698 for Sculta vs 207,960 for bpy, which is 2.4×.

### Where Sculta's tokens go

The gap comes from discovery, not from the language.

| | Sculta | bpy |
|---|---:|---:|
| Episodes that read docs first | 36/36 | 0/36 |
| Median model calls up to and including the first build | 3 | 1 |
| Median prompt tokens up to the first build | 15,434 | 3,134 |
| Mean model calls per episode | 4.0 | 2.1 |
| Mean doc-read tokens (o200k) | 2,235 | 0 |
| Mean visible completion tokens | 489 | 908 |

A typical Sculta episode goes like this:
1. `sculta --help`, often together with `sculta eval --help`, which is rejected.
2. `sculta spec`.
3. Write the script and build it.

The roughly 2.2k tokens of help and spec are then re-sent on every later call. Every bpy episode built on its
first call. The models already know bpy.

Sculta scripts are about half the size of the bpy scripts: 489 vs 908 visible completion tokens.

A cold Sculta episode needs at least two calls: one to read the docs and one to build. With Claude Code's
fixed cost of about 2.5k tokens per call, that is already about 8k tokens, against bpy's median of 4k. So
**a 2× token win over bpy is out of reach cold.** It is only realistic when the spec is already in context
(the warm case).

### Mechanical vs organic

| Category | Arm | First-try pass | Pass within 3 | Median tokens | Total tokens |
|---|---|---:|---:|---:|---:|
| mechanical | Sculta | 13/18 (72%) | 17/18 (94%) | 22,724 | 440,281 |
| mechanical | bpy | 16/18 (89%) | 17/18 (94%) | 3,705 | 135,720 |
| organic | Sculta | 15/18 (83%) | 17/18 (94%) | 19,337 | 427,673 |
| organic | bpy | 11/18 (61%) | 15/18 (83%) | 4,329 | 266,129 |

The two arms split by category:
- **Organic props:** Sculta wins on accuracy. bpy's organic failures are booleans that come out
  non-manifold and unions that leave extra components (snowman, cactus, curved horn). Sculta's
  `revolve`/`sweep` and its manifold-by-construction booleans avoid both. On these props bpy's median token
  cost also rises, because of retries.
- **Mechanical props:** bpy wins on first try. Most of Sculta's mechanical misses are the discarded-pipeline
  trap described under [Idioms](#idioms-in-failed-first-sculta-builds).

### Per model

| Model | Sculta first-try | bpy first-try | Sculta pass ≤3 | bpy pass ≤3 | Sculta median tok | bpy median tok |
|---|---:|---:|---:|---:|---:|---:|
| Haiku 5.5 | 9/12 (75%) | 9/12 (75%) | 12/12 (100%) | 10/12 (83%) | 26,906 | 4,323 |
| Sonnet 5.5 | 7/12 (58%) | 6/12 (50%) | 10/12 (83%) | 10/12 (83%) | 15,733 | 10,870 |
| Opus 5.5 | 12/12 (100%) | 12/12 (100%) | 12/12 (100%) | 12/12 (100%) | 19,204 | 3,656 |

### Per prop, including the props Sculta lost

"Lost" means Sculta has fewer passes within 3 than bpy, or the same number of passes at a higher median token
cost. Each cell is n = 3, so one episode moves a rate by 33 points.

| Prop | Cat | Sculta first-try | bpy first-try | Sculta pass ≤3 | bpy pass ≤3 | Sculta median tok | bpy median tok | Sculta |
|---|---|---:|---:|---:|---:|---:|---:|---|
| hinge_leaf | mech | 2/3 | 3/3 | 2/3 | 3/3 | 22,940 | 3,888 | **lost** |
| open_end_wrench | mech | 3/3 | 2/3 | 3/3 | 3/3 | 15,654 | 3,703 | **lost** (tokens) |
| chain_link_plate | mech | 3/3 | 3/3 | 3/3 | 3/3 | 15,735 | 3,674 | **lost** (tokens) |
| dovetail_slide | mech | 3/3 | 3/3 | 3/3 | 3/3 | 19,675 | 3,708 | **lost** (tokens) |
| vent_grille | mech | 1/3 | 3/3 | 3/3 | 3/3 | 32,706 | 3,617 | **lost** |
| pipe_elbow | mech | 1/3 | 2/3 | 3/3 | 2/3 | 31,964 | 18,765 | won |
| snowman | orga | 3/3 | 1/3 | 3/3 | 2/3 | 16,023 | 25,405 | won |
| mushroom | orga | 2/3 | 2/3 | 3/3 | 3/3 | 22,939 | 4,275 | **lost** (tokens) |
| teardrop | orga | 3/3 | 2/3 | 3/3 | 3/3 | 17,118 | 18,813 | won |
| cactus | orga | 2/3 | 1/3 | 2/3 | 1/3 | 26,112 | 21,706 | won |
| rubber_duck | orga | 2/3 | 3/3 | 3/3 | 3/3 | 15,459 | 3,535 | **lost** (tokens) |
| curved_horn | orga | 3/3 | 2/3 | 3/3 | 3/3 | 15,731 | 4,383 | **lost** (tokens) |

Sculta lost 8 of the 12 props:
- 6 of those are losses on tokens only: both arms passed the same number of times.
- The other 2 are accuracy losses, both caused by the discarded-pipeline trap. On hinge_leaf, Sculta had
  fewer passes within 3 (2/3 vs 3/3). On vent_grille, Sculta passed first try only 1/3 vs 3/3; both arms
  passed within 3.

Sculta won 4 props, all where bpy needed retries or failed: pipe_elbow, snowman, teardrop and cactus.

### Errors Sculta printed, exploratory runs included

The idiom table further down only sees graded builds. Most of the friction happened in exploratory runs,
before the first build.

| Error (normalised) | Times | Episodes | With a `fix:`/`hint:` |
|---|---:|---:|---:|
| `` unknown flag '--help'. Run `sculta --help`. `` (from `sculta eval --help`) | 18 | 18 | 0 |
| `list comprehension: expected 'range(...)' after 'in', got '['` | 5 | 3 | 0 |
| `` unknown subcommand '…'. Run `sculta --help`. `` (`help`, `docs`) | 5 | 5 | 0 |
| `arithmetic: expected number` (from `[..] + [..]` list concatenation) | 4 | 3 | 0 |
| `unexpected character '…'` (`.method()` chaining, `//` comments) | 3 | 2 | 3 |
| `unexpected '/'` (from Python `//` floor division) | 2 | 1 | 0 |
| `` \| cut(): missing operand `` | 1 | 1 | 0 |
| `unknown spec topic 'sweep'` | 1 | 1 | 0 |

The `; fix:` hints from #366 showed up 3 times, in 2 episodes. Both agents applied the suggested line
verbatim on their next run, and both episodes passed. The 4 errors that most often cost agents a turn have no
hint at all.

### Idioms in failed first Sculta builds

There were 8 failed first builds. Each idiom is counted once per episode.

| Idiom | Episodes | Share |
|---|---:|---:|
| bare `name \| op(...)` statement (result discarded) | 5 | 62% |
| keyword args unknown to Sculta (`radius=`/`height=`/`size=`) | 1 | 12% |
| operand-less `cut(...)`/`add(...)` statement line | 1 | 12% |

The failure categories of those first builds were:
- `bbox_err`: 4
- `normal_cons`: 2
- exported only the last named part: 1
- runtime error: 1

None of these is an OpenSCAD or CadQuery idiom. Agents read the spec first and wrote Sculta-Pipe. The
dominant failure is **silent**. An agent writes `plate = box(..)` and then `plate | cut(..)` on its own line.
Sculta evaluates that line, throws the result away, exits 0 and exports the uncut plate. If the cutter has a
name (`b = cyl(..)`, then `a | cut(b)`), the part exported is the cutter. Sculta does print a `NOTE` when
several parts exist and only the last is exported. Sonnet acted on that note in pipe_elbow. There is no
warning for the discarded result itself.

Failed first bpy builds (9 episodes): 5 had extra components, 4 were non-manifold.

### What would move the numbers

In order of expected effect:
1. **Warn or error on a discarded pipeline statement**, for example: `line N: result of 'plate | cut(..)' is
   discarded; did you mean 'plate = plate | cut(..)'?`. That would have caught 5 of the 8 failed first
   builds. With it, Sculta's first-try rate could reach about 33/36.
2. **Accept `--help` on every subcommand, and add `sculta help [topic]`.** That fixes 23 rejected commands
   in 20 episodes. Better still, put the core spec directly into `sculta --help`, which every agent ran
   first, to save one call per episode (about 2.5k–5k tokens).
3. **Hints or support for Python habits:** `for x in [..]`, `[..] + [..]` and `//`. The concatenation error
   (`arithmetic: expected number`) points agents the wrong way.

Items 1 and 2 help the first-try rate and tokens. None of them gets a cold Sculta episode below bpy's
one-call cost. See [Where Sculta's tokens go](#where-scultas-tokens-go).

### Limitations

- **One model family, one rep.** Claude models know bpy well from pretraining. Other families may differ,
  and per-prop cells are n = 3.
- **Hidden thinking is not counted** (see Total tokens). Sculta episodes make about twice as many calls, so
  the missing output most likely understates Sculta's cost. It cannot flip the token verdict.
- **Claude Code's fixed per-call prompt** is included in total tokens. Task tokens remove it, and the ratio
  barely changes (0.46× → 0.41×).
- **No latency figures.** Wall-clock time is not reported, because the host was heavily loaded during the run.

### Run notes

During the run, other jobs on the host drove the load average to about 150 and nearly filled swap. Grading
stalled: one grade used 11 s of CPU and took 16 minutes. As a result, 20 episodes ran past the 1800 s
wall-clock limit, and 5 of them had been scored as agent failures.

`--max-turns` bounds the agent, so a timeout can only come from the host. The harness now voids a timed-out
episode as an infrastructure error, and a resume reruns it. The limit is `COLD_START_EPISODE_TIMEOUT`
(default 3600 s).

The 20 episodes were rerun with the same configuration once the load had dropped:
- 3 of them timed out again and passed on a third pass.
- Every voided row is still in `trials.jsonl`. The last write per key wins.

One Haiku Sculta teardrop mesh from a voided run was re-graded by hand: it passes (IoU 1.0).
