//! Opt-in JSON-RPC 2.0 stdio MCP server for `forma-gamedev`.
//!
//! Exposes 5 focused game-development tools without touching `forma-mcp`'s core token budget:
//! - `gamedev_presets`: List engine presets (Godot, Unity, Unreal, Three.js, Bevy) & naming rules.
//! - `gamedev_check`: Run the 8-check Game-Readiness QA Gate on `.forma`/`.glb`/`.obj`/`.stl` or inline script.
//! - `gamedev_compile`: Compile a multi-part scene or mesh into a game-ready `.glb` (non-boolean batching,
//!   world-scale UV0, lightmap UV1, MikkTSpace tangents, optional raycast AO/toon `COLOR_0`, Forsyth vertex
//!   cache optimization, LOD chain, CoACD convex colliders, `SOCKET_` nodes, `KHR_materials_unlit`).
//! - `gamedev_lods`: Generate a watertight LOD chain (`LOD0..N`) with volume-drift & ACMR metrics.
//! - `gamedev_collider`: Generate physics colliders (`box`, `sphere`, `capsule`, `convex_hull`, `convex_decomp`).

use crate::collider::{generate_colliders, ColliderKind};
use crate::engine::{GameEngine, PivotMode, SocketSpec};
use crate::lod::{generate_lod_chain, LodOptions};
use crate::pack_glb::{compile_game_mesh, compile_game_scene, CompileOptions};
use crate::qa::{audit_game_mesh, audit_game_scene, QaOptions};
use crate::uvs::Uv0Mode;
use crate::vcolor::BakeOptions;
use crate::{load_game_path_or_inline, LoadedGameInput};
use serde_json::{json, Value};
use std::io::{self, BufRead, Write};
use std::path::Path;
use std::str::FromStr;

#[must_use]
pub fn tools_list_json() -> Value {
    json!([
        {
            "name": "gamedev_presets",
            "description": "List built-in target game engine presets (godot, unity, unreal, threejs, bevy), naming conventions (UBX_/UCX_/-convcolonly/SOCKET_/_LODN), and default budgets.",
            "inputSchema": {
                "type": "object",
                "properties": {}
            }
        },
        {
            "name": "gamedev_check",
            "description": "Run the 8-check deterministic Game-Readiness QA Gate (tri budget, draw calls, watertightness, degenerate tris, UV texel density, Forsyth ACMR, scale sanity, pivot grounding) on a .forma/.glb/.obj/.stl file or inline Forma-Pipe script.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "input": { "type": "string", "description": "Path to .forma/.glb/.obj/.stl or inline Forma-Pipe script" },
                    "engine": { "type": "string", "enum": ["godot", "unity", "unreal", "threejs", "bevy"] },
                    "max_tris": { "type": "integer" },
                    "max_draw_calls": { "type": "integer" },
                    "require_grounded": { "type": "boolean" }
                },
                "required": ["input"]
            }
        },
        {
            "name": "gamedev_compile",
            "description": "Compile a Forma script or mesh into an engine-ready binary .glb with non-boolean multi-material batching, pivot normalization, world-scale box UV0, lightmap UV1, MikkTSpace TANGENT, optional raycast AO/toon COLOR_0, Forsyth vertex-cache optimization, LODs, CoACD convex colliders, and SOCKET_ nodes.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "input": { "type": "string", "description": "Path to .forma/.glb/.obj/.stl or inline Forma-Pipe script" },
                    "out": { "type": "string", "description": "Output .glb file path" },
                    "engine": { "type": "string", "enum": ["godot", "unity", "unreal", "threejs", "bevy"] },
                    "name": { "type": "string", "description": "Asset root name used for LOD/collider naming" },
                    "pivot": { "type": "string", "enum": ["keep", "bottom_center", "center", "bottom_corner"] },
                    "uv0_mode": { "type": "string", "enum": ["box", "atlas"], "description": "UV0 mode: world-scale box projection or Hullyeah adaptive non-overlapping ARAP+MaxRects atlas" },
                    "box_uv_meters": { "type": "number", "description": "Meters per UV0 tile when uv0_mode=box (default 1.0)" },
                    "generate_uv1": { "type": "boolean" },
                    "uv1_res": { "type": "integer" },
                    "generate_tangents": { "type": "boolean" },
                    "bake_vcolor": { "type": "boolean", "description": "Bake raycast AO + Z gradient + directional ramp into COLOR_0" },
                    "ao_rays": { "type": "integer" },
                    "toon_steps": { "type": "integer" },
                    "unlit": { "type": "boolean", "description": "Emit KHR_materials_unlit" },
                    "optimize_vcache": { "type": "boolean" },
                    "lod_ratios": { "type": "array", "items": { "type": "number" } },
                    "collider": { "type": "string", "enum": ["none", "box", "sphere", "capsule", "convex_hull", "convex_decomp"] },
                    "max_hulls": { "type": "integer" },
                    "sockets": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "name": { "type": "string" },
                                "position": { "type": "array", "items": { "type": "number" }, "minItems": 3, "maxItems": 3 }
                            },
                            "required": ["name", "position"]
                        }
                    }
                },
                "required": ["input", "out"]
            }
        },
        {
            "name": "gamedev_lods",
            "description": "Generate a watertight LOD chain (LOD0..N) with triangle counts, volume-error %, and Forsyth ACMR metrics, optionally exporting to .glb.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "input": { "type": "string" },
                    "engine": { "type": "string", "enum": ["godot", "unity", "unreal", "threejs", "bevy"] },
                    "name": { "type": "string" },
                    "ratios": { "type": "array", "items": { "type": "number" } },
                    "out": { "type": "string", "description": "Optional .glb output path containing the LOD chain" }
                },
                "required": ["input"]
            }
        },
        {
            "name": "gamedev_collider",
            "description": "Generate engine-named physics colliders (box, sphere, capsule, convex_hull, or CoACD-style convex_decomp) with concavity & tightness metrics, optionally exporting to .glb.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "input": { "type": "string" },
                    "engine": { "type": "string", "enum": ["godot", "unity", "unreal", "threejs", "bevy"] },
                    "name": { "type": "string" },
                    "kind": { "type": "string", "enum": ["box", "sphere", "capsule", "convex_hull", "convex_decomp"] },
                    "max_hulls": { "type": "integer" },
                    "concavity_threshold": { "type": "number" },
                    "out": { "type": "string", "description": "Optional .glb output path" }
                },
                "required": ["input"]
            }
        }
    ])
}

fn parse_engine(args: &Value) -> crate::Result<GameEngine> {
    match args.get("engine").and_then(Value::as_str) {
        Some(s) => GameEngine::from_str(s),
        None => Ok(GameEngine::Godot),
    }
}

fn call_tool(name: &str, args: &Value) -> std::result::Result<Value, String> {
    match name {
        "gamedev_presets" => {
            let presets: Vec<_> = GameEngine::ALL.iter().map(|e| e.preset()).collect();
            Ok(json!({ "presets": presets }))
        }
        "gamedev_check" => {
            let input = args
                .get("input")
                .and_then(Value::as_str)
                .ok_or("missing required 'input'")?;
            let engine = parse_engine(args).map_err(|e| e.to_string())?;
            let mut opts = QaOptions::for_engine(engine);
            if let Some(v) = args.get("max_tris").and_then(Value::as_u64) {
                opts.max_tris = v as usize;
            }
            if let Some(v) = args.get("max_draw_calls").and_then(Value::as_u64) {
                opts.max_draw_calls = v as usize;
            }
            if let Some(v) = args.get("require_grounded").and_then(Value::as_bool) {
                opts.require_grounded = v;
            }
            let (loaded, _) = load_game_path_or_inline(input).map_err(|e| e.to_string())?;
            let report = match loaded {
                LoadedGameInput::Mesh(m) => audit_game_mesh(&m, &opts),
                LoadedGameInput::Scene(s) => audit_game_scene(&s, &opts),
            }
            .map_err(|e| e.to_string())?;
            serde_json::to_value(report).map_err(|e| e.to_string())
        }
        "gamedev_compile" => {
            let input = args
                .get("input")
                .and_then(Value::as_str)
                .ok_or("missing required 'input'")?;
            let out_path = args
                .get("out")
                .and_then(Value::as_str)
                .ok_or("missing required 'out'")?;
            let engine = parse_engine(args).map_err(|e| e.to_string())?;
            let (loaded, inferred_name) =
                load_game_path_or_inline(input).map_err(|e| e.to_string())?;
            let asset_name = args
                .get("name")
                .and_then(Value::as_str)
                .map_or(inferred_name, str::to_string);

            let mut opts = CompileOptions::for_engine(engine, asset_name);
            if let Some(p) = args.get("pivot").and_then(Value::as_str) {
                opts.pivot = PivotMode::from_str(p).map_err(|e| e.to_string())?;
            }
            if let Some(um) = args.get("uv0_mode").and_then(Value::as_str) {
                opts.uv0_mode = Uv0Mode::from_str(um).map_err(|e| e.to_string())?;
            }
            if let Some(s) = args.get("box_uv_meters").and_then(Value::as_f64) {
                opts.box_uv_meters = Some(s);
            }
            if let Some(b) = args.get("generate_uv1").and_then(Value::as_bool) {
                opts.generate_uv1 = b;
            }
            if let Some(r) = args.get("uv1_res").and_then(Value::as_u64) {
                opts.uv1_res = r as u32;
            }
            if let Some(b) = args.get("generate_tangents").and_then(Value::as_bool) {
                opts.generate_tangents = b;
            }
            if args
                .get("bake_vcolor")
                .and_then(Value::as_bool)
                .unwrap_or(false)
            {
                let mut bake = BakeOptions::default();
                if let Some(rays) = args.get("ao_rays").and_then(Value::as_u64) {
                    bake.ao_rays = rays as usize;
                }
                if let Some(steps) = args.get("toon_steps").and_then(Value::as_u64) {
                    bake.toon_steps = Some(steps.clamp(2, 16) as u8);
                }
                opts.bake_vcolor = Some(bake);
            }
            if let Some(b) = args.get("unlit").and_then(Value::as_bool) {
                opts.unlit = b;
            }
            if let Some(b) = args.get("optimize_vcache").and_then(Value::as_bool) {
                opts.optimize_vcache = b;
            }
            if let Some(arr) = args.get("lod_ratios").and_then(Value::as_array) {
                opts.lod_ratios = arr.iter().filter_map(Value::as_f64).collect();
            }
            if let Some(c) = args.get("collider").and_then(Value::as_str) {
                if c.eq_ignore_ascii_case("none") {
                    opts.collider = None;
                } else {
                    opts.collider = Some(ColliderKind::from_str(c).map_err(|e| e.to_string())?);
                }
            }
            if let Some(mh) = args.get("max_hulls").and_then(Value::as_u64) {
                opts.max_hulls = mh as usize;
            }
            if let Some(socks) = args.get("sockets").and_then(Value::as_array) {
                for s in socks {
                    let sname = s
                        .get("name")
                        .and_then(Value::as_str)
                        .ok_or("socket missing 'name'")?;
                    let pos = s
                        .get("position")
                        .and_then(Value::as_array)
                        .ok_or("socket missing 'position'")?;
                    if pos.len() != 3 {
                        return Err(format!("socket '{sname}' position must have 3 floats"));
                    }
                    opts.sockets.push(SocketSpec {
                        name: sname.to_string(),
                        position: [
                            pos[0].as_f64().ok_or("non-numeric socket x")?,
                            pos[1].as_f64().ok_or("non-numeric socket y")?,
                            pos[2].as_f64().ok_or("non-numeric socket z")?,
                        ],
                    });
                }
            }

            let compiled = match loaded {
                LoadedGameInput::Mesh(m) => compile_game_mesh(&m, &opts),
                LoadedGameInput::Scene(s) => compile_game_scene(&s, &opts),
            }
            .map_err(|e| e.to_string())?;

            let p = Path::new(out_path);
            if let Some(parent) = p.parent() {
                if !parent.as_os_str().is_empty() {
                    std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
                }
            }
            std::fs::write(p, &compiled.glb).map_err(|e| e.to_string())?;
            Ok(json!({
                "out": out_path,
                "report": compiled.report
            }))
        }
        "gamedev_lods" => {
            let input = args
                .get("input")
                .and_then(Value::as_str)
                .ok_or("missing required 'input'")?;
            let engine = parse_engine(args).map_err(|e| e.to_string())?;
            let (loaded, inferred_name) =
                load_game_path_or_inline(input).map_err(|e| e.to_string())?;
            let asset_name = args
                .get("name")
                .and_then(Value::as_str)
                .map_or(inferred_name, str::to_string);
            let ratios: Vec<f64> = args
                .get("ratios")
                .and_then(Value::as_array)
                .map(|a| a.iter().filter_map(Value::as_f64).collect())
                .filter(|v: &Vec<f64>| !v.is_empty())
                .unwrap_or_else(|| vec![0.5, 0.25]);
            let mesh = loaded.into_merged_mesh().map_err(|e| e.to_string())?;
            let levels = generate_lod_chain(
                &asset_name,
                &mesh,
                &LodOptions {
                    ratios: ratios.clone(),
                    engine,
                },
            )
            .map_err(|e| e.to_string())?;

            let mut out_written = None;
            if let Some(out_path) = args.get("out").and_then(Value::as_str) {
                let mut opts = CompileOptions::for_engine(engine, &asset_name);
                opts.lod_ratios = ratios;
                opts.collider = None;
                let compiled = compile_game_mesh(&mesh, &opts).map_err(|e| e.to_string())?;
                std::fs::write(out_path, &compiled.glb).map_err(|e| e.to_string())?;
                out_written = Some(out_path.to_string());
            }

            let summaries: Vec<_> = levels.into_iter().map(|l| l.summary).collect();
            Ok(json!({
                "engine": engine.as_str(),
                "asset_name": asset_name,
                "out": out_written,
                "lods": summaries
            }))
        }
        "gamedev_collider" => {
            let input = args
                .get("input")
                .and_then(Value::as_str)
                .ok_or("missing required 'input'")?;
            let engine = parse_engine(args).map_err(|e| e.to_string())?;
            let (loaded, inferred_name) =
                load_game_path_or_inline(input).map_err(|e| e.to_string())?;
            let asset_name = args
                .get("name")
                .and_then(Value::as_str)
                .map_or(inferred_name, str::to_string);
            let kind = match args.get("kind").and_then(Value::as_str) {
                Some(k) => ColliderKind::from_str(k).map_err(|e| e.to_string())?,
                None => ColliderKind::ConvexDecomp,
            };
            let max_hulls = args
                .get("max_hulls")
                .and_then(Value::as_u64)
                .unwrap_or(8) as usize;
            let concavity_threshold = args
                .get("concavity_threshold")
                .and_then(Value::as_f64)
                .unwrap_or(0.08);
            let mesh = loaded.into_merged_mesh().map_err(|e| e.to_string())?;
            let (_, report) = generate_colliders(
                &asset_name,
                &mesh,
                kind,
                engine,
                max_hulls,
                concavity_threshold,
            )
            .map_err(|e| e.to_string())?;

            let mut out_written = None;
            if let Some(out_path) = args.get("out").and_then(Value::as_str) {
                let mut opts = CompileOptions::for_engine(engine, &asset_name);
                opts.collider = Some(kind);
                opts.max_hulls = max_hulls;
                opts.concavity_threshold = concavity_threshold;
                let compiled = compile_game_mesh(&mesh, &opts).map_err(|e| e.to_string())?;
                std::fs::write(out_path, &compiled.glb).map_err(|e| e.to_string())?;
                out_written = Some(out_path.to_string());
            }

            Ok(json!({
                "out": out_written,
                "report": report
            }))
        }
        other => Err(format!("unknown forma-gamedev MCP tool '{other}'")),
    }
}

/// Handle a single JSON-RPC 2.0 request value and return an optional response.
#[must_use]
pub fn handle_request(req: &Value) -> Option<Value> {
    let id = req.get("id").cloned();
    let method = req.get("method").and_then(Value::as_str).unwrap_or("");
    let params = req.get("params").cloned().unwrap_or(Value::Null);

    match method {
        "initialize" => id.map(|id_val| {
            json!({
                "jsonrpc": "2.0",
                "id": id_val,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": { "tools": {} },
                    "serverInfo": {
                        "name": "forma-gamedev",
                        "version": env!("CARGO_PKG_VERSION")
                    }
                }
            })
        }),
        "notifications/initialized" | "initialized" => None,
        "ping" => id.map(|id_val| json!({ "jsonrpc": "2.0", "id": id_val, "result": {} })),
        "tools/list" => id.map(|id_val| {
            json!({
                "jsonrpc": "2.0",
                "id": id_val,
                "result": { "tools": tools_list_json() }
            })
        }),
        "tools/call" => {
            let tool_name = params.get("name").and_then(Value::as_str).unwrap_or("");
            let args = params.get("arguments").cloned().unwrap_or_else(|| json!({}));
            let content = match call_tool(tool_name, &args) {
                Ok(val) => {
                    let txt = serde_json::to_string_pretty(&val).unwrap_or_default();
                    json!({
                        "content": [{ "type": "text", "text": txt }],
                        "isError": false
                    })
                }
                Err(msg) => json!({
                    "content": [{ "type": "text", "text": msg }],
                    "isError": true
                }),
            };
            id.map(|id_val| {
                json!({
                    "jsonrpc": "2.0",
                    "id": id_val,
                    "result": content
                })
            })
        }
        other => id.map(|id_val| {
            json!({
                "jsonrpc": "2.0",
                "id": id_val,
                "error": {
                    "code": -32601,
                    "message": format!("method not found: {other}")
                }
            })
        }),
    }
}

/// Run the JSON-RPC 2.0 stdio server loop until EOF.
pub fn serve_stdio() -> io::Result<()> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = stdout.lock();

    for line in stdin.lock().lines() {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let resp = match serde_json::from_str::<Value>(trimmed) {
            Ok(req) => handle_request(&req),
            Err(e) => Some(json!({
                "jsonrpc": "2.0",
                "id": Value::Null,
                "error": { "code": -32700, "message": format!("parse error: {e}") }
            })),
        };
        if let Some(r) = resp {
            writeln!(out, "{r}")?;
            out.flush()?;
        }
    }
    Ok(())
}
