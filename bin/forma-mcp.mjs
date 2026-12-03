#!/usr/bin/env node
/**
 * forma-3d-mcp — Minimal-schema stdio JSON-RPC 2.0 MCP server (4 tools, 721 o200k tokens).
 * Powered by Forma's bundled pure-Rust WebAssembly engine (zero external dependencies).
 */

import { readFileSync } from "node:fs";
import { stat, writeFile } from "node:fs/promises";
import { extname } from "node:path";
import { performance } from "node:perf_hooks";
import { createInterface } from "node:readline";
import { loadForma } from "../lib/index.mjs";
import { writeBlendFromGlbBytes } from "./blend-bridge.mjs";

const VERSION = JSON.parse(
  readFileSync(new URL("../package.json", import.meta.url), "utf-8")
).version;

function buildToolsSchema(specPipe) {
  return [
    {
      name: "eval",
      description: `Run transactional Forma-Pipe code; returns bbox/vol/manifold diff.\n${specPipe}`,
      inputSchema: {
        type: "object",
        properties: {
          code: { type: "string" },
          strict: { type: "boolean" },
        },
        required: ["code"],
      },
    },
    {
      name: "inspect",
      description: "Scene invariants/tags, or topic spec if topic set.",
      inputSchema: {
        type: "object",
        properties: {
          topic: { type: "string" },
        },
      },
    },
    {
      name: "tx",
      description: "CoW snapshot: checkpoint|rollback|undo|reset.",
      inputSchema: {
        type: "object",
        properties: {
          action: { type: "string", enum: ["checkpoint", "rollback", "undo", "reset"] },
          tag: { type: "string" },
        },
        required: ["action"],
      },
    },
    {
      name: "export",
      description: "Export .glb/.step/.3mf/.stl/.obj/.svg/.blend or 4-view .png.",
      inputSchema: {
        type: "object",
        properties: {
          path: { type: "string" },
          part: { type: "string" },
          scene: { type: "boolean" },
          size: { type: "integer" },
        },
        required: ["path"],
      },
    },
  ];
}

async function handleToolCall(engine, session, name, args) {
  try {
    if (name === "eval") {
      if (typeof args?.code !== "string") {
        return [true, "ERR: missing 'code' string"];
      }
      const strict = args.strict == null ? true : Boolean(args.strict);
      const obs = session.eval(args.code, { strict });
      return [false, obs.text];
    }
    if (name === "inspect") {
      if (typeof args?.topic === "string" && args.topic.trim().length > 0) {
        return [false, engine.specTopic(args.topic)];
      }
      const obs = session.inspect();
      return [false, obs.text];
    }
    if (name === "tx") {
      const action = typeof args?.action === "string" ? args.action : "";
      const tag = typeof args?.tag === "string" ? args.tag : "default";
      const msg = session.tx(action, tag);
      return [false, msg];
    }
    if (name === "export") {
      if (typeof args?.path !== "string") {
        return [true, "ERR: missing 'path'"];
      }
      const p = args.path;
      const ext = extname(p).replace(/^\./, "").toLowerCase();
      if (args.scene === true) {
        const partsCount = Object.keys(session.inspect().parts ?? {}).length;
        const size = Number.isInteger(args.size) ? args.size : 512;
        if (ext === "png") {
          const t0 = performance.now();
          const bytes = session.exportScenePngBytes(size);
          await writeFile(p, bytes);
          const ms = performance.now() - t0;
          return [
            false,
            `OK rendered ${size}x${size} scene quad preview '${p}' (parts=${partsCount}) [${ms.toFixed(2)}ms]`,
          ];
        }
        if (ext === "svg") {
          const t0 = performance.now();
          const svg = session.exportSceneSvg();
          await writeFile(p, svg, "utf-8");
          const ms = performance.now() - t0;
          return [
            false,
            `OK drew scene engineering blueprint '${p}' (parts=${partsCount}) [${ms.toFixed(2)}ms]`,
          ];
        }
        if (ext === "blend") {
          await writeBlendFromGlbBytes(session.exportSceneBytes(), p);
          const byteLen = (await stat(p)).size;
          return [false, `OK exported multi-node scene '${p}' (${byteLen} bytes, parts=${partsCount})`];
        }
        if (ext !== "glb") {
          return [
            true,
            `ERR: multi-node scene export requires .glb, .blend, .png, or .svg (got '.${ext}')`,
          ];
        }
        const bytes = session.exportSceneBytes();
        await writeFile(p, bytes);
        return [false, `OK exported multi-node scene '${p}' (${bytes.length} bytes, parts=${partsCount})`];
      }
      const part = typeof args.part === "string" ? args.part : "";
      const size = Number.isInteger(args.size) ? args.size : 512;
      const t0 = performance.now();
      if (ext === "blend") {
        await writeBlendFromGlbBytes(session.exportBytes("glb", { part }), p);
      } else {
        const bytes = session.exportBytes(ext, { part, size });
        await writeFile(p, bytes);
      }
      const ms = performance.now() - t0;
      if (ext === "png") {
        return [false, `OK rendered ${size}x${size} quad preview '${p}' [${ms.toFixed(2)}ms]`];
      }
      if (ext === "svg") {
        return [false, `OK drew engineering blueprint '${p}' [${ms.toFixed(2)}ms]`];
      }
      const inv = session.invariants(part);
      return [
        false,
        `OK exported '${p}' V=${inv.verts} F=${inv.faces} WT=${inv.watertight ? "ok" : "BAD"} NM=${inv.non_manifold_edges} vol=${Number(inv.volume).toFixed(3)}`,
      ];
    }
    return [true, `ERR: unknown tool '${name}'`];
  } catch (err) {
    return [true, `ERR: ${err instanceof Error ? err.message : String(err)}`];
  }
}

async function runServer() {
  let engine = await loadForma();
  const specPipe = engine.spec({ dialect: "pipe", gbnf: false });
  const tools = buildToolsSchema(specPipe);
  let session = engine.createSession();

  const rl = createInterface({ input: process.stdin, crlfDelay: Infinity });
  const send = (obj) => process.stdout.write(JSON.stringify(obj) + "\n");

  for await (const line of rl) {
    const trimmed = line.trim();
    if (!trimmed) continue;

    let req;
    try {
      req = JSON.parse(trimmed);
    } catch (err) {
      send({
        jsonrpc: "2.0",
        id: null,
        error: { code: -32700, message: `parse error: ${err.message}` },
      });
      continue;
    }

    if (!req || typeof req !== "object" || Array.isArray(req)) continue;
    if (req.id === undefined) continue;
    const { id, method } = req;

    if (method === "initialize") {
      send({
        jsonrpc: "2.0",
        id,
        result: {
          protocolVersion: "2024-11-05",
          capabilities: { tools: {} },
          serverInfo: { name: "forma-mcp", version: VERSION },
        },
      });
    } else if (method === "ping") {
      send({ jsonrpc: "2.0", id, result: {} });
    } else if (method === "tools/list") {
      send({ jsonrpc: "2.0", id, result: { tools } });
    } else if (method === "tools/call") {
      const name = req.params?.name ?? "";
      const args = req.params?.arguments ?? {};
      const [isError, text] = await handleToolCall(engine, session, name, args);
      if (engine._trapped) {
        engine = await loadForma(undefined, { fresh: true });
        session = engine.createSession();
      }
      send({
        jsonrpc: "2.0",
        id,
        result: {
          content: [{ type: "text", text }],
          isError,
        },
      });
    } else {
      send({
        jsonrpc: "2.0",
        id,
        error: { code: -32601, message: `method not found: ${method}` },
      });
    }
  }
  session.free();
}

runServer().catch((err) => {
  process.stderr.write(`ERR: ${err instanceof Error ? err.message : String(err)}\n`);
  process.exit(1);
});
