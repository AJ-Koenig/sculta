# `forma-gamedev` — Opt-In Pure-Rust Game-Asset Compiler for Forma

![forma-gamedev v0.1 release visual](assets/forma_gamedev_release.png)

`forma-gamedev` is an opt-in companion crate, CLI, and stdio MCP server that turns parametric Forma scripts (`.forma`) or meshes (`.glb`/`.obj`/`.stl`/`.3mf`) into engine-ready binary `.glb` assets for **Godot 4**, **Unity**, **Unreal Engine 5**, **Three.js**, and **Bevy**.

It is excluded from `workspace.default-members` and adds **zero bytes** to core `forma` / `forma.wasm` and **zero tokens** to core `forma-mcp`.

## What It Does

- **Non-boolean multi-material batching**: Merges multi-part scenes into a single LOD0 mesh with 1 primitive per distinct deduplicated material (minimum draw calls, zero CSG union artifacts).
- **World-scale uniform box UV0 (`TEXCOORD_0`)**: Z-up-aligned box projection (`1 UV = N m`) so walls, trim, and props share identical texel density with upright vertical grain.
- **Lightmap UV1 (`TEXCOORD_1`)**: Non-overlapping `[0, 1]^2` shelf-packed atlas with mipmap-safe gutter padding (`gutter_px / map_res`) for Unreal Lightmass, Unity Progressive Lightmapper, and Godot SDFGI.
- **MikkTSpace-compatible tangents (`TANGENT`)**: Orthogonalized `VEC4` tangents with bitangent handedness computed *before* vertex-cache reordering.
- **Procedural vertex color baker (`COLOR_0`)**: Deterministic Fibonacci-hemisphere raycast Ambient Occlusion, Z-height vertical gradient, smooth or quantized N-step toon ramp, and convex edge-wear highlight, plus optional `KHR_materials_unlit`.
- **Tom Forsyth (2006) vertex cache & fetch optimization**: Linear-speed 32-entry LRU post-transform index reordering + first-use vertex fetch reordering with before/after ACMR & ATVR metrics.
- **Physics colliders (`box`, `sphere`, `capsule`, `convex_hull`, `convex_decomp`)**: Pure-Rust exact 3D incremental convex hull + CoACD-inspired recursive watertight plane-bisection convex decomposition (keeps arches, doorways, and hollow frames passable!).
- **Automatic watertight LOD chains (`LOD0..N`)**: QEM decimation with volume-drift % and ACMR metrics.
- **Engine naming & socket conventions**:
  - **Godot 4**: `-convcolonly` placed on **both** the glTF node name and mesh name (required by Godot 4's glTF importer), `_LOD0..N`, `SOCKET_*`.
  - **Unreal Engine 5**: `UBX_` / `USP_` / `UCP_` / `UCX_<name>_NN`, `<name>_LOD0..N`, `SOCKET_*`.
  - **Unity / Three.js / Bevy**: `<name>_LOD0..N`, `<name>_COL_NN`, `SOCKET_*`, `extras.forma_role`.
- **8-check Game-Readiness QA Gate (`check`)**: Validates triangle budget, draw calls, watertightness, degenerate triangles, UV texel density, vertex-cache ACMR, metric scale sanity, and pivot grounding (exit code `3` on failure for CI pipelines).

## Quick Start

```bash
# Build opt-in binary
cargo build --release -p forma-gamedev

# List engine presets
forma-gamedev presets

# Run 8-check QA gate (CI exit code 3 on failure)
forma-gamedev check prop.forma --engine godot --require-grounded

# Compile a multi-part Forma scene into a Godot 4 .glb with AO vertex colors, LODs,
# CoACD convex colliders, lightmap UV1, MikkTSpace tangents, and attachment sockets
forma-gamedev compile turret.forma --out turret.glb \
  --engine godot \
  --pivot bottom_center \
  --box-uv 1.0 \
  --uv1 \
  --bake-ao --ao-rays 16 \
  --lods 0.5,0.25 \
  --collider convex_decomp --max-hulls 8 \
  --socket Muzzle=0,0.6,1.2

# Compile a stylized cel-shaded / unlit prop
forma-gamedev compile crate.forma --out crate_toon.glb \
  --engine unity --bake-ao --toon 3 --unlit --collider box
```

## Opt-In MCP Server (`forma-gamedev --mcp`)

Add alongside `forma-mcp` when working on game-engine asset pipelines:

```json
{
  "mcpServers": {
    "forma-gamedev": {
      "command": "/path/to/target/release/forma-gamedev",
      "args": ["--mcp"]
    }
  }
}
```

Exposes 5 tools: `gamedev_presets`, `gamedev_check`, `gamedev_compile`, `gamedev_lods`, `gamedev_collider`.
