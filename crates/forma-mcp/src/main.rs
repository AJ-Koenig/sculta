//! forma-mcp: Minimal-schema stdio JSON-RPC 2.0 MCP server (<800 o200k tokens across 4 tools).
//!
//! Tools:
//!   1. `eval`    — Execute transactional Forma-Pipe code; returns compact state & spatial diff
//!   2. `inspect` — Return scene invariants/tags or a domain topic spec without mutating state
//!   3. `tx`      — Copy-on-write snapshot control (`checkpoint`, `rollback`, `undo`, `reset`)
//!   4. `export`  — Export `.glb`, `.step`, `.3mf`, `.stl`, `.obj`, `.svg`, `.blend` (via Blender bridge), or 4-view `.png`

use forma_core::Scene;
use forma_lang::{eval_script, spec_topic, Dialect, SPEC_PIPE};
use serde_json::{json, Value};
use std::io::{self, Write};
use std::path::PathBuf;

fn tools_schema() -> Value {
    json!([
        {
            "name": "eval",
            "description": format!("Run transactional Forma-Pipe code; returns bbox/vol/manifold diff.\n{SPEC_PIPE}"),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "code": { "type": "string" },
                    "strict": { "type": "boolean" }
                },
                "required": ["code"]
            }
        },
        {
            "name": "inspect",
            "description": "Scene invariants/tags, or topic spec if topic set.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "topic": { "type": "string" }
                }
            }
        },
        {
            "name": "tx",
            "description": "CoW snapshot: checkpoint|rollback|undo|reset.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": { "type": "string", "enum": ["checkpoint", "rollback", "undo", "reset"] },
                    "tag": { "type": "string" }
                },
                "required": ["action"]
            }
        },
        {
            "name": "export",
            "description": "Export .glb/.step/.3mf/.stl/.obj/.svg/.blend or 4-view .png.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "path": { "type": "string" },
                    "part": { "type": "string" },
                    "scene": { "type": "boolean" },
                    "size": { "type": "integer" }
                },
                "required": ["path"]
            }
        }
    ])
}

fn handle_tool_call(scene: &mut Scene, name: &str, args: &Value) -> (bool, String) {
    match name {
        "eval" => {
            let Some(code) = args.get("code").and_then(|v| v.as_str()) else {
                return (true, "ERR: missing 'code' string".into());
            };
            scene.strict_manifold = args.get("strict").and_then(|v| v.as_bool()).unwrap_or(true);
            match eval_script(scene, Dialect::Pipe, code) {
                Ok(obs) => (false, obs.text),
                Err(e) => (true, format!("ERR: {e}")),
            }
        }
        "inspect" => {
            if let Some(topic) = args.get("topic").and_then(|v| v.as_str()).filter(|s| !s.is_empty()) {
                match spec_topic(topic) {
                    Ok(s) => (false, s.to_string()),
                    Err(e) => (true, format!("ERR: {e}")),
                }
            } else {
                (false, scene.observe(0.0, None).text)
            }
        }
        "tx" => {
            let action = args.get("action").and_then(|v| v.as_str()).unwrap_or("");
            let tag = args.get("tag").and_then(|v| v.as_str()).unwrap_or("default");
            let res: Result<String, String> = match action {
                "checkpoint" => {
                    scene.checkpoint(tag);
                    Ok(format!("OK checkpoint '{tag}' saved (parts={})", scene.part_names().len()))
                }
                "rollback" => scene
                    .rollback(tag)
                    .map(|_| format!("OK rolled back to '{tag}'\n{}", scene.observe(0.0, None).text))
                    .map_err(|e| e.to_string()),
                "undo" => scene
                    .undo()
                    .map(|_| format!("OK undo\n{}", scene.observe(0.0, None).text))
                    .map_err(|e| e.to_string()),
                "reset" => {
                    *scene = Scene::new();
                    Ok("OK scene reset".into())
                }
                _ => Err(format!(
                    "unknown tx action '{action}' (valid: checkpoint, rollback, undo, reset)"
                )),
            };
            match res {
                Ok(msg) => (false, msg),
                Err(e) => (true, format!("ERR: {e}")),
            }
        }
        "export" => {
            let Some(p) = args.get("path").and_then(|v| v.as_str()) else {
                return (true, "ERR: missing 'path'".into());
            };
            let part = args.get("part").and_then(|v| v.as_str());
            let path = PathBuf::from(p);
            let ext = path
                .extension()
                .and_then(|s| s.to_str())
                .map(|s| s.to_lowercase())
                .unwrap_or_default();
            let is_scene = args.get("scene").and_then(|v| v.as_bool()).unwrap_or(false);
            if is_scene {
                if ext == "png" {
                    let sz = args.get("size").and_then(|v| v.as_u64()).unwrap_or(512) as usize;
                    let t0 = std::time::Instant::now();
                    match scene.render_preview_scene(&path, sz) {
                        Ok(()) => (
                            false,
                            format!(
                                "OK rendered {sz}x{sz} scene quad preview '{p}' (parts={}) [{:.2}ms]",
                                scene.part_names().len(),
                                t0.elapsed().as_secs_f64() * 1000.0
                            ),
                        ),
                        Err(e) => (true, format!("ERR: {e}")),
                    }
                } else if ext == "svg" {
                    let t0 = std::time::Instant::now();
                    match scene.export_blueprint_svg_scene(&path) {
                        Ok(()) => (
                            false,
                            format!(
                                "OK drew scene engineering blueprint '{p}' (parts={}) [{:.2}ms]",
                                scene.part_names().len(),
                                t0.elapsed().as_secs_f64() * 1000.0
                            ),
                        ),
                        Err(e) => (true, format!("ERR: {e}")),
                    }
                } else {
                    match scene.export_scene_path(&path) {
                        Ok(byte_len) => (
                            false,
                            format!(
                                "OK exported multi-node scene '{p}' ({byte_len} bytes, parts={})",
                                scene.part_names().len()
                            ),
                        ),
                        Err(e) => (true, format!("ERR: {e}")),
                    }
                }
            } else if ext == "png" {
                let sz = args.get("size").and_then(|v| v.as_u64()).unwrap_or(512) as usize;
                let t0 = std::time::Instant::now();
                match scene.render_preview(&path, part, sz) {
                    Ok(()) => (
                        false,
                        format!("OK rendered {sz}x{sz} quad preview '{p}' [{:.2}ms]", t0.elapsed().as_secs_f64() * 1000.0),
                    ),
                    Err(e) => (true, format!("ERR: {e}")),
                }
            } else if ext == "svg" {
                let t0 = std::time::Instant::now();
                match scene.export_blueprint_svg(&path, part) {
                    Ok(()) => (
                        false,
                        format!("OK drew engineering blueprint '{p}' [{:.2}ms]", t0.elapsed().as_secs_f64() * 1000.0),
                    ),
                    Err(e) => (true, format!("ERR: {e}")),
                }
            } else {
                match scene.export(&path, part) {
                    Ok(inv) => (
                        false,
                        format!(
                            "OK exported '{p}' V={} F={} WT={} NM={} vol={:.3}",
                            inv.verts,
                            inv.faces,
                            if inv.watertight { "ok" } else { "BAD" },
                            inv.non_manifold_edges,
                            inv.volume
                        ),
                    ),
                    Err(e) => (true, format!("ERR: {e}")),
                }
            }
        }
        other => (true, format!("ERR: unknown tool '{other}'")),
    }
}

fn write_line(out: &io::Stdout, payload: &Value) -> bool {
    let mut lock = io::BufWriter::new(out.lock());
    writeln!(lock, "{payload}").is_ok() && lock.flush().is_ok()
}

fn main() {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut scene = Scene::new();

    loop {
        let mut line = String::new();
        match stdin.read_line(&mut line) {
            Ok(0) => break,
            Ok(_) => {}
            Err(_) => break,
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let req: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(e) => {
                let err = json!({
                    "jsonrpc": "2.0",
                    "id": null,
                    "error": { "code": -32700, "message": format!("parse error: {e}") }
                });
                if !write_line(&stdout, &err) {
                    break;
                }
                continue;
            }
        };

        let id = req.get("id").cloned();
        let method = req.get("method").and_then(|v| v.as_str()).unwrap_or("");

        // Notifications have no id -> no response
        if id.is_none() {
            continue;
        }
        let id = id.unwrap();

        let resp = match method {
            "initialize" => json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": { "tools": {} },
                    "serverInfo": { "name": "forma-mcp", "version": env!("CARGO_PKG_VERSION") }
                }
            }),
            "ping" => json!({ "jsonrpc": "2.0", "id": id, "result": {} }),
            "tools/list" => json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": { "tools": tools_schema() }
            }),
            "tools/call" => {
                let params = req.get("params").cloned().unwrap_or(json!({}));
                let name = params.get("name").and_then(|v| v.as_str()).unwrap_or("");
                let args = params.get("arguments").cloned().unwrap_or(json!({}));
                // Neither stdin nor stdout lock is held across handle_tool_call (avoids lock-order
                // deadlock with scoped worker threads in boolean.rs), and panics are isolated.
                let (is_err, text) = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    handle_tool_call(&mut scene, name, &args)
                })) {
                    Ok(res) => res,
                    Err(payload) => {
                        let msg = payload
                            .downcast_ref::<&str>()
                            .copied()
                            .or_else(|| payload.downcast_ref::<String>().map(|s| s.as_str()))
                            .unwrap_or("internal panic");
                        (true, format!("ERR: internal panic in tool '{name}': {msg}"))
                    }
                };
                json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "result": {
                        "content": [{ "type": "text", "text": text }],
                        "isError": is_err
                    }
                })
            }
            _ => json!({
                "jsonrpc": "2.0",
                "id": id,
                "error": { "code": -32601, "message": format!("method not found: {method}") }
            }),
        };

        if !write_line(&stdout, &resp) {
            break;
        }
    }
}
