# Cold-start benchmark: cold_v1_claude

## Headline

| Arm | Episodes | First-try pass | Pass within 3 | Total tokens | Median tokens/episode | Mean tokens/episode | Read docs | Cost (USD) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| sculta | 36 | 28/36 (78%) | 34/36 (94%) | 867,954 | 22,125 | 24,110 | 36/36 (100%) | 0.0000 |
| bpy | 36 | 27/36 (75%) | 32/36 (89%) | 401,849 | 4,019 | 11,162 | 0/36 (0%) | 0.0000 |

**Pass criterion** (Sculta first-try rate >= bpy, and total tokens >= 2x lower): first-try 78% vs 75% -> met; tokens bpy/Sculta = 0.46x -> NOT met. **Overall: FAIL.**

Excluding the fixed prompt Claude Code re-sends on every call (claude-haiku-5-5: 2,557, claude-sonnet-5-5: 2,536, claude-opus-5-5: 2,413 tokens per call; system prompt + Bash tool schema), task tokens are Sculta 504,698 vs bpy 207,960: bpy/Sculta = 0.41x.

## Mechanical vs organic

| Category | Arm | First-try pass | Pass within 3 | Median tokens | Total tokens |
|---|---|---:|---:|---:|---:|
| mechanical | sculta | 13/18 (72%) | 17/18 (94%) | 22,724 | 440,281 |
| mechanical | bpy | 16/18 (89%) | 17/18 (94%) | 3,705 | 135,720 |
| organic | sculta | 15/18 (83%) | 17/18 (94%) | 19,337 | 427,673 |
| organic | bpy | 11/18 (61%) | 15/18 (83%) | 4,329 | 266,129 |

## Per model

| Model | Sculta first-try | bpy first-try | Sculta pass<=3 | bpy pass<=3 | Sculta median tok | bpy median tok |
|---|---:|---:|---:|---:|---:|---:|
| claude-haiku-5-5 | 9/12 (75%) | 9/12 (75%) | 12/12 (100%) | 10/12 (83%) | 26,906 | 4,323 |
| claude-opus-5-5 | 12/12 (100%) | 12/12 (100%) | 12/12 (100%) | 12/12 (100%) | 19,204 | 3,656 |
| claude-sonnet-5-5 | 7/12 (58%) | 6/12 (50%) | 10/12 (83%) | 10/12 (83%) | 15,733 | 10,870 |

## Per prop

Lost = Sculta has a lower pass-within-3 count than bpy, or equal passes at higher median tokens.

| Prop | Cat | Sculta first-try | bpy first-try | Sculta pass<=3 | bpy pass<=3 | Sculta median tok | bpy median tok | Sculta |
|---|---|---:|---:|---:|---:|---:|---:|---|
| hinge_leaf | mech | 2/3 (67%) | 3/3 (100%) | 2/3 (67%) | 3/3 (100%) | 22,940 | 3,888 | lost |
| open_end_wrench | mech | 3/3 (100%) | 2/3 (67%) | 3/3 (100%) | 3/3 (100%) | 15,654 | 3,703 | lost |
| chain_link_plate | mech | 3/3 (100%) | 3/3 (100%) | 3/3 (100%) | 3/3 (100%) | 15,735 | 3,674 | lost |
| dovetail_slide | mech | 3/3 (100%) | 3/3 (100%) | 3/3 (100%) | 3/3 (100%) | 19,675 | 3,708 | lost |
| vent_grille | mech | 1/3 (33%) | 3/3 (100%) | 3/3 (100%) | 3/3 (100%) | 32,706 | 3,617 | lost |
| pipe_elbow | mech | 1/3 (33%) | 2/3 (67%) | 3/3 (100%) | 2/3 (67%) | 31,964 | 18,765 | won |
| snowman | orga | 3/3 (100%) | 1/3 (33%) | 3/3 (100%) | 2/3 (67%) | 16,023 | 25,405 | won |
| mushroom | orga | 2/3 (67%) | 2/3 (67%) | 3/3 (100%) | 3/3 (100%) | 22,939 | 4,275 | lost |
| teardrop | orga | 3/3 (100%) | 2/3 (67%) | 3/3 (100%) | 3/3 (100%) | 17,118 | 18,813 | won |
| cactus | orga | 2/3 (67%) | 1/3 (33%) | 2/3 (67%) | 1/3 (33%) | 26,112 | 21,706 | won |
| rubber_duck | orga | 2/3 (67%) | 3/3 (100%) | 3/3 (100%) | 3/3 (100%) | 15,459 | 3,535 | lost |
| curved_horn | orga | 3/3 (100%) | 2/3 (67%) | 3/3 (100%) | 3/3 (100%) | 15,731 | 4,383 | lost |

## Token breakdown (means per episode)

| Arm | Prompt | Completion | Reasoning | Tool output | Doc reads | Error text | API calls | Tool calls | Builds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| sculta | 23,621 | 489 | n/a | 3,067 | 2,235 | 1 | 4.0 | 3.9 | 1.3 |
| bpy | 10,255 | 908 | n/a | 226 | 0 | 1 | 2.1 | 1.7 | 1.4 |
Claude Code streams thinking as an empty block with a signature, and each message's usage as of message_start. Completion is therefore the visible output (text + tool input, o200k), not billed output; hidden thinking is not in any column.


## Errors Sculta printed in any run, exploratory included (39 lines)

| Error (normalised) | Times | Episodes | With a fix/hint |
|---|---:|---:|---:|
| `` ERR: unknown flag '…'. Run `sculta --help`. `` | 18 | 18 | 0 |
| `` ERR: line N: list comprehension: expected '…' after '…', got '…' `` | 5 | 3 | 0 |
| `` ERR: unknown subcommand '…'. Run `sculta --help`. `` | 5 | 5 | 0 |
| `` ERR: line N: arithmetic: expected number `` | 4 | 3 | 0 |
| `` ERR: line N: unexpected character '…' `` | 3 | 2 | 3 |
| `` ERR: line N: unexpected '…' `` | 2 | 1 | 0 |
| `` ERR: line N: \| cut(): missing operand `` | 1 | 1 | 0 |
| `` ERR: unknown spec topic '…' (valid: deform, curves, uv, remesh, scene) `` | 1 | 1 | 0 |

## Idioms in failed first Sculta attempts (8 episodes)

Counted once per episode. This list scopes a later OpenSCAD/CadQuery dialect front-end.

| Idiom | Episodes | Share of failed first attempts |
|---|---:|---:|
| bare `name | op(...)` statement (result discarded) | 5 | 62% |
| keyword args unknown to Sculta (radius=/height=/size=) | 1 | 12% |
| operand-less `cut(...)`/`add(...)` statement line | 1 | 12% |

Failure category of the first Sculta build: geometry: bbox_err ×4, geometry: normal_cons ×2, geometry: exported only the last named part ×1, runtime_error ×1

`; fix:` hints (#366): shown on 0 failed builds; the agent's next build contained the suggested line 0 times.

## Failure categories of failed first bpy attempts (9 episodes)

| Category | Episodes |
|---|---:|
| geometry: components | 5 |
| geometry: non_manifold | 4 |

## Run configuration

```json
{
  "tag": "cold_v1_claude",
  "backend": "claude-code",
  "models": [
    "claude-haiku-5-5",
    "claude-sonnet-5-5",
    "claude-opus-5-5"
  ],
  "arms": [
    "sculta",
    "bpy"
  ],
  "reps": 1,
  "reasoning": "low",
  "temperature": 0.0,
  "props_sha256": "28e750218117aae4e1e65c36eb2e3adaa7d249d7e2fd5a704be7c56d652cb526",
  "sculta": {
    "path": "target/release/sculta built at 651469a (feat/error-fix-hints, #366)",
    "version": "sculta 0.4.6",
    "fix_hints_present": true,
    "probe_fix": [
      "box(1,2,3);"
    ]
  },
  "blender": "/Applications/Blender.app/Contents/MacOS/Blender",
  "max_attempts": 3,
  "max_tool_calls": 16,
  "started": "2026-12-09T14:31:37",
  "overhead": {
    "claude-haiku-5-5": {
      "model": "claude-haiku-5-5",
      "first_call_prompt_tokens": 2593,
      "per_call_overhead": 2557,
      "reply": "DONE"
    },
    "claude-sonnet-5-5": {
      "model": "claude-sonnet-5-5",
      "first_call_prompt_tokens": 2572,
      "per_call_overhead": 2536,
      "reply": "DONE"
    },
    "claude-opus-5-5": {
      "model": "claude-opus-5-5",
      "first_call_prompt_tokens": 2449,
      "per_call_overhead": 2413,
      "reply": "DONE"
    }
  }
}
```
