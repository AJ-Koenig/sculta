# `forma-gamedev` — Opt-In Pure-Rust Game-Asset Compiler for Forma

![forma-gamedev v0.1 release visual](assets/forma_gamedev_release.png)

`forma-gamedev` is an opt-in companion crate, CLI, and stdio MCP server that turns parametric Forma scripts (`.forma`) or meshes (`.glb`/`.obj`/`.stl`/`.3mf`) into engine-ready binary `.glb` assets for **Godot 4**, **Unity**, **Unreal Engine 5**, **Three.js**, and **Bevy**.

It is excluded from `workspace.default-members` and adds **zero bytes** to core `forma` / `forma.wasm` and **zero tokens** to core `forma-mcp`.

## What It Does

- **Non-boolean multi-material batching**: Merges multi-part scenes into a single LOD0 mesh with 1 primitive per distinct deduplicated material (minimum draw calls, zero CSG union artifacts) — or collapses all materials into **1 single draw call** with `--bake-maps <res>`.
- **World-scale uniform box UV0, Hullyeah Atlas UV0, 1-Draw Palette UV0, or CAD Trim-Sheet UV0 (`--uv0-mode box|atlas|palette|trim_sheet`)**:
  - `box`: Z-up-aligned box projection (`1 UV = N m`) for tiling modular kits.
  - `atlas`: Hullyeah's adaptive non-overlapping `[0,1]^2` atlas for baked PBR props.
  - `palette` (`--palette-uv`): Packs all Forma `mat(...)` slots into a tiny `64×64` Albedo + Packed ORM palette PNG (`NEAREST` clamp sampler, zero swatch bleed) for **1 single draw call** (Synty / KayKit / LowPolyCrate stylized workflow).
  - `trim_sheet` (`--trim-sheet ultimate|layout.json`): Insomniac "Ultimate Trim" style horizontal strip snapper routing faces automatically by Forma's semantic CAD tags (`bevel`/`chamfer`/`fillet`, `top`, `side`, `bottom`) aligned to each face's longest edge.
- **Exact Pre-Triangulation Face-Weighted Normals (`--weighted-normals`)**: Computes area-weighted (`area^p`) smooth normals directly on Forma's un-triangulated `PolyMesh` n-gons and `bevel` tags *before* triangulation — keeping large planar panels optically flat while bevels catch crisp specular highlights (Star Citizen / Alien: Isolation mid-poly hard-surface workflow).
- **`KHR_materials_variants` Multi-Skin Finishes (`--variant Name=mat:r,g,b[:m[:r]];...`)**: Packs multiple named material themes (`Default`, `Desert`, `Arctic`, `Rusted`) inside **one `.glb`** with shared geometry and UVs (works in both multi-material and `--palette-uv` 1-draw-call modes).
- **Parametric Modular Kit Splitter (`forma-gamedev split <kit.forma> --out-dir <dir>`)**: Authors an entire modular wall/prop kit in one `.forma` script and splits every named part in parallel into individually `Y=0`-grounded `.glb` tiles (+ optional `.tscn` / `.manifest.json` + combined `kit_manifest.json`) for Godot `GridMap`/`MeshLibrary`, Unity Prefabs, and Unreal snap grids.
- **Hullyeah Adaptive Lightmap UV1 (`TEXCOORD_1`)**: Ported from [`wrong-nebula/hullyeah`](https://github.com/wrong-nebula/hullyeah) — compiled-in `int8` Per-Mesh UV Strategy Controller (`1,468 B`, Top-2 selection) + Per-Edge UV Seam Scorer (`748 B`), material-aware flood-fill + fold-free small-island absorption, fold-safe local-global 2D ARAP relaxation, exact 2D convex-hull OBB + recursive hollow/L-shape splitting, and MaxRects (`BSSF`/`BAF`/`BLSF`/`ContactBl`) × 4 sort orders × 90° rotation with mipmap-safe gutters (**+12 to +28 pp** UV coverage, `0` overlaps).
- **MikkTSpace-compatible tangents (`TANGENT`)**: Orthogonalized `VEC4` tangents with bitangent handedness computed *before* vertex-cache reordering.
- **59× Faster `Fast-SDF-AO` + BVH Raytrace Vertex Baker (`COLOR_0`, `--ao-mode fast_sdf|raytrace`)**: Pure-Rust CPU port of [`wrong-nebula/Fast-SDF-AO`](https://github.com/wrong-nebula/Fast-SDF-AO) (exact Felzenszwalb–Huttenlocher 3D separable EDT + 5-cone SDF marching) calibrated with Hullyeah's `844 B` `int8` Multi-Cone SDF-AO MLP (`16→24→12→1`), plus BVH-accelerated exact raycast fallback, Z-height vertical gradient, smooth or quantized N-step toon ramp, convex edge-wear highlight, and optional `KHR_materials_unlit`.
- **UV-Preserving + Error-Bounded Watertight LODs (`LOD0..N`)**: Garland–Heckbert QEM guided by Hullyeah's `796 B` `int8` Feature-Preservation MLP (`14` live 1-ring descriptors) with **LOD0 UV0 seam-protected edge interpolation** (`preserved_uvs`), **cumulative signed-volume drift guard (`<= 15%`)** so low-poly archways never collapse, material-seam lock, `25×` boundary preservation planes, link-condition manifold guards, and BVH-accelerated Hausdorff % deviation.
- **High-to-Low PBR Texture Baker (`--bake-maps <res>`)**: Multi-core pure-Rust rasterizer + BVH closest-point transfer baking **Albedo**, **glTF Packed ORM (`R=AO, G=Roughness, B=Metallic`)**, and **Tangent-Space Normal** maps with 3-pixel seam dilation and zero-dep embedded PNGs — collapsing multi-material meshes into **1 single draw call** (`draw_calls_lod0 == 1`).
- **`u16` Index Buffers + `KHR_mesh_quantization` (`--quantize`)**: Automatic `UNSIGNED_SHORT` (`u16`) indices when `V <= 65,535` plus opt-in glTF 2.0 `KHR_mesh_quantization` (`i16` positions + node TRS dequant, `i8` normals/tangents, `u16` normalized UVs, `u8` colors) for **~1.6–2.0× smaller `.glb`** files.
- **Tom Forsyth (2006) vertex cache & fetch optimization**: Linear-speed 32-entry LRU post-transform index reordering + first-use vertex fetch reordering with before/after ACMR & ATVR metrics.
- **Engine-Safe Physics Colliders (`box`, `sphere`, `capsule`, `convex_hull`, `convex_decomp`)**: Exact 3D incremental convex hull with `--max-hull-verts` (**default `32`** for PhysX/Jolt/UE5 `UCX_` limits) + Hullyeah's `1,248 B` `int8` split-plane scorer + PCA & XY-diagonal candidate planes for **2.5–4.7× faster** watertight CoACD convex decomposition (keeps arches, doorways, and hollow frames passable).
- **Multi-Core Batch Compiler + Native Godot 4 `.tscn` & Cross-Engine `.manifest.json`**: `forma-gamedev batch <dir> --out-dir <out> --jobs N` compiles entire directories in parallel across CPU cores, with optional `--tscn` (`StaticBody3D` + `ConvexPolygonShape3D` + `Marker3D` sockets) and `--manifest` JSON sidecars.
- **Engine naming & socket conventions**:
  - **Godot 4**: `-convcolonly` placed on **both** the glTF node name and mesh name (required by Godot 4's glTF importer), `_LOD0..N`, `SOCKET_*`, plus optional `.tscn` scene sidecar.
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

# Compile a multi-part Forma scene into a quantized Godot 4 .glb + native .tscn + .manifest.json
# with Fast-SDF-AO, UV-preserving LODs, V<=32 CoACD colliders, lightmap UV1, and attachment sockets
forma-gamedev compile turret.forma --out turret.glb \
  --engine godot \
  --pivot bottom_center \
  --box-uv 1.0 \
  --uv1 \
  --bake-ao --ao-mode fast_sdf \
  --lods 0.5,0.25 \
  --collider convex_decomp --max-hulls 8 --max-hull-verts 32 \
  --quantize \
  --tscn --manifest \
  --socket Muzzle=0,0.6,1.2

# Bake multi-material asset into 1 single draw call with embedded 512px Albedo + ORM + Normal maps
forma-gamedev compile turret.forma --out turret_1draw.glb \
  --engine unity --uv0-mode atlas --bake-ao --bake-maps 512 --quantize

# Batch-compile a whole folder of .forma assets across all CPU cores with .tscn + .manifest.json
forma-gamedev batch assets/props/ --out-dir build/godot/ \
  --engine godot --pivot bottom_center --bake-ao --lods 0.5,0.25 \
  --collider convex_decomp --quantize --tscn --manifest --jobs 8

# Mid-poly hard-surface with Face-Weighted Normals, Ultimate Trim UVs & KHR_materials_variants
forma-gamedev compile armor_panel.forma --out armor_panel.glb \
  --engine unreal --weighted-normals --trim-sheet ultimate \
  --variant "Desert=armor_blue:0.78,0.64,0.42:0.15:0.75" \
  --variant "Arctic=armor_blue:0.86,0.90,0.95:0.20:0.45" \
  --quantize

# 1-draw-call stylized indie prop using a tiny 64x64 color-palette swatch atlas
forma-gamedev compile turret.forma --out turret_palette.glb \
  --engine godot --palette-uv --bake-ao --toon 4 --quantize

# Split a multi-part parametric kit (.forma) into individually Y=0-grounded tiles + kit_manifest.json
forma-gamedev split dungeon_kit.forma --out-dir build/dungeon_tiles/ \
  --engine godot --weighted-normals --palette-uv --quantize --tscn --manifest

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
