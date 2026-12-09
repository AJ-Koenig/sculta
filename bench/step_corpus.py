#!/usr/bin/env python3
"""Seeded STEP corpus: grade Sculta's checked analytic STEP export against OpenCASCADE.

Every program is a pure function of (seed, index), so the first N programs of a 10,000-program
nightly run are exactly the N programs of a PR run. Each family exercises one way a curved tool
meets a part (bores, cross-drills, tees, pockets, grooves, chamfers, oblique cuts, bevels, shells,
threads, sheet-metal bends, gears, patterns, assemblies).

For each program the CLI writes `.step`; the `sculta-check` header stamp says which solids were
written analytically (and how many of their faces were demoted to facets) and which fell back to
facets (and why). With `--occt`, OpenCASCADE then
loads the file and judges it:

  invalid      BRepCheck_Analyzer rejects the shape            (must be 0)
  missed       analytic output that OCCT rejects, or whose OCCT volume is off the stamp (must be 0)
  vol_err      |OCCT volume - stamped B-Rep volume| / volume   (must be <= 1e-4)

With `--unchecked BIN` (a CLI built with `--features sculta-core/step-unchecked`), every solid the
checker rejected is re-exported without the check and judged by OCCT too, which splits downgrades
into true catches and unneeded downgrades (checker false positives).

The committed baseline (`bench/step_corpus_baseline.json`) records each program's outcome. A run
fails if a program that was analytic in the baseline now falls back, so analytic coverage can only
grow; a program that newly lifts is reported as an improvement to fold into the baseline.

Usage:
    cargo build --release -p sculta-cli
    # PR gate: 300 programs (+ the sculta#358 fixtures) through OCCT against the baseline
    uv run --python 3.12 --with cadquery-ocp python bench/step_corpus.py --count 300 --occt \\
        --baseline bench/step_corpus_baseline.json
    # Nightly: 10k programs, checker-vs-OCCT comparison, metrics for publishing
    cargo build --release -p sculta-cli --features sculta-core/step-unchecked --target-dir target/unchecked
    uv run --python 3.12 --with cadquery-ocp python bench/step_corpus.py --count 10000 --occt \\
        --unchecked target/unchecked/release/sculta --metrics-out step_corpus_metrics.json
    # Refresh the baseline after an intended improvement
    uv run --python 3.12 --with cadquery-ocp python bench/step_corpus.py --count 300 --occt \\
        --write-baseline bench/step_corpus_baseline.json
    # Print one program
    python3 bench/step_corpus.py --show 17
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

DEFAULT_SEED = 358
VOL_REL_TOL = 1e-4

_UNIT_MM = [
    ("CONVERSION_BASED_UNIT('INCH'", 25.4),
    ("CONVERSION_BASED_UNIT('FOOT'", 304.8),
    ("SI_UNIT(.MILLI.,.METRE.)", 1.0),
    ("SI_UNIT(.CENTI.,.METRE.)", 10.0),
    ("SI_UNIT(.MICRO.,.METRE.)", 1e-3),
    ("SI_UNIT($,.METRE.)", 1000.0),
]


@dataclass(frozen=True)
class Program:
    pid: str
    family: str
    src: str
    scene: bool = False

    @property
    def digest(self) -> str:
        return hashlib.sha256(f"{self.scene}\n{self.src}".encode()).hexdigest()[:12]


# --------------------------------------------------------------------------- program families


def f(x: float) -> str:
    return f"{x:.4g}"


def segs(r: random.Random) -> int:
    return r.choice([16, 24, 32, 48, 64])


def fam_plate_holes(r: random.Random) -> tuple[str, bool]:
    w, d, t = r.uniform(20, 80), r.uniform(15, 60), r.uniform(2, 8)
    nx, ny = r.randint(1, 3), r.randint(1, 2)
    hr = r.uniform(0.8, min(w / nx, d / ny) / 5)
    pts = [
        (-w / 2 + (i + 0.5) * w / nx + r.uniform(-0.3, 0.3), -d / 2 + (j + 0.5) * d / ny, 0)
        for i in range(nx)
        for j in range(ny)
    ]
    at = ", ".join(f"({f(x)}, {f(y)}, 0)" for x, y, _ in pts)
    return (
        f'units("mm")\npart = box({f(w)}, {f(d)}, {f(t)}) | cut(cyl({f(hr)}, {f(t * 2 + 2)}, segs={segs(r)}), at=[{at}])\n',
        False,
    )


def fam_counterbore(r: random.Random) -> tuple[str, bool]:
    w, t = r.uniform(20, 50), r.uniform(4, 10)
    hr = r.uniform(1.5, w / 8)
    cr = hr * r.uniform(1.4, 2.0)
    depth = t * r.uniform(0.25, 0.6)
    n = segs(r)
    if r.random() < 0.5:
        tool = f"cyl({f(cr)}, {f(depth + 1)}, segs={n}, z0={f(t / 2 - depth)})"
    else:
        tool = f"cone({f(hr)}, {f(cr + 0.5)}, {f(depth + 0.5)}, segs={n}, z0={f(t / 2 - depth)})"
    return (
        f'units("mm")\npart = box({f(w)}, {f(w)}, {f(t)}) | cut(cyl({f(hr)}, {f(t * 2 + 2)}, segs={n})) | cut({tool})\n',
        False,
    )


def fam_cross_drill(r: random.Random) -> tuple[str, bool]:
    big, h = r.uniform(5, 20), r.uniform(20, 60)
    small = big * r.uniform(0.15, 0.6)
    zc = h * r.uniform(0.3, 0.7)
    off = r.choice([0.0, 0.0, big * r.uniform(0.05, 0.3)])
    return (
        f'units("mm")\npart = cyl({f(big)}, {f(h)}, segs={segs(r)}, z0=0) | cut(cyl({f(small)}, {f(big * 3)}, segs={segs(r)}, rot=(90, 0, 0), at=({f(off)}, 0, {f(zc)})))\n',
        False,
    )


def fam_tee(r: random.Random) -> tuple[str, bool]:
    r1, l1 = r.uniform(5, 15), r.uniform(40, 80)
    r2 = r1 * r.choice([r.uniform(0.3, 0.9), 1.0])
    n = segs(r)
    return (
        f'units("mm")\npart = cyl({f(r1)}, {f(l1)}, segs={n}, rot=(0, 90, 0)) | add(cyl({f(r2)}, {f(r1 * 2 + 10)}, segs={n}, z0=0))\n',
        False,
    )


def fam_sphere_pocket(r: random.Random) -> tuple[str, bool]:
    a, b, c = r.uniform(20, 50), r.uniform(20, 50), r.uniform(8, 20)
    sr = r.uniform(2, min(a, b, c) * 0.45)
    x, y = r.uniform(-a / 5, a / 5), r.uniform(-b / 5, b / 5)
    zc = c / 2 + r.uniform(-0.4, 0.4) * sr
    return (
        f'units("mm")\npart = box({f(a)}, {f(b)}, {f(c)}) | cut(sphere({f(sr)}, segs={segs(r)}, at=({f(x)}, {f(y)}, {f(zc)})))\n',
        False,
    )


def fam_torus_groove(r: random.Random) -> tuple[str, bool]:
    big, h = r.uniform(8, 25), r.uniform(15, 50)
    tr = r.uniform(0.6, min(3, big / 4))
    zc = h * r.uniform(0.25, 0.75)
    return (
        f'units("mm")\npart = cyl({f(big)}, {f(h)}, segs={segs(r)}, z0=0) | cut(torus({f(big)}, {f(tr)}, segs={segs(r)}, at=(0, 0, {f(zc)})))\n',
        False,
    )


def fam_revolve_shaft(r: random.Random) -> tuple[str, bool]:
    r1 = r.uniform(4, 12)
    r2 = r1 * r.uniform(0.4, 0.85)
    h1, c, h2 = r.uniform(5, 20), r.uniform(0.5, 3), r.uniform(10, 30)
    prof = [(0, 0), (r1, 0), (r1, h1), (r2, h1 + c), (r2, h1 + c + h2), (0, h1 + c + h2)]
    pts = ", ".join(f"({f(x)}, {f(z)})" for x, z in prof)
    return f'units("mm")\npart = revolve([{pts}], segs={segs(r)})\n', False


def fam_oblique_cut(r: random.Random) -> tuple[str, bool]:
    big, h = r.uniform(5, 15), r.uniform(20, 50)
    ang = r.uniform(10, 50)
    return (
        f'units("mm")\npart = cyl({f(big)}, {f(h)}, segs={segs(r)}, z0=0) | cut(box({f(big * 6)}, {f(big * 6)}, {f(h)}) | rot({f(ang)}, 0, 0) | move(0, 0, {f(h * 1.2)}))\n',
        False,
    )


def fam_bevel(r: random.Random) -> tuple[str, bool]:
    a, b, c = r.uniform(10, 40), r.uniform(10, 40), r.uniform(5, 20)
    w = r.uniform(0.5, min(a, b, c) / 5)
    sel = r.choice(["vertical", "top_rim", "all", "sharp"])
    return f'units("mm")\npart = box({f(a)}, {f(b)}, {f(c)}) | bevel({sel}, {f(w)}, segs={r.randint(1, 4)})\n', False


def fam_shell(r: random.Random) -> tuple[str, bool]:
    t = r.uniform(0.8, 2.5)
    if r.random() < 0.5:
        body = f"box({f(r.uniform(20, 50))}, {f(r.uniform(20, 50))}, {f(r.uniform(10, 30))})"
    else:
        body = f"cyl({f(r.uniform(8, 20))}, {f(r.uniform(10, 30))}, segs={segs(r)})"
    return f'units("mm")\npart = {body} | shell({f(t)})\n', False


def fam_thread_nut(r: random.Random) -> tuple[str, bool]:
    # sculta#358 family: a hex nut cut by a thread plus a core cylinder.
    major = r.uniform(3, 8)
    pitch = r.uniform(0.6, 1.6)
    depth = pitch * 0.6
    turns = r.uniform(4, 8)
    flat = major * r.uniform(1.6, 2.2)
    h = pitch * turns * r.uniform(0.7, 0.9)
    core = major - depth + 0.01
    return (
        'units("mm")\n'
        f"_cutter = thread({f(major - depth)}, {f(major)}, {f(pitch)}, {f(turns)}) | move(0, 0, {f(-pitch)}) "
        f"| add(cyl({f(core)}, {f(h + 3 * pitch)}, segs={r.choice([32, 64])}, z0={f(-pitch)}))\n"
        f"part = cyl({f(flat)}, {f(h)}, segs=6, z0=0) | cut(_cutter)\n",
        False,
    )


def fam_bent_flange(r: random.Random) -> tuple[str, bool]:
    # sculta#358 family: a base sheet joined to a bent flange profile.
    t = r.uniform(0.8, 3)
    ri = t * r.uniform(0.5, 2)
    ro = ri + t
    theta = math.radians(r.choice([30, 45, 60, 90, r.uniform(20, 100)]))
    leg = r.uniform(5, 20)
    n = r.randint(4, 10)
    width = r.uniform(30, 90)
    base = r.uniform(15, 40)
    outer = [(ro * math.sin(theta * k / n), ro - ro * math.cos(theta * k / n)) for k in range(n + 1)]
    d = (math.cos(theta), math.sin(theta))
    nrm = (-math.sin(theta), math.cos(theta))
    end_o = (outer[-1][0] + leg * d[0], outer[-1][1] + leg * d[1])
    end_i = (end_o[0] + t * nrm[0], end_o[1] + t * nrm[1])
    inner = [(ri * math.sin(theta * k / n), ro - ri * math.cos(theta * k / n)) for k in range(n, -1, -1)]
    prof = [(-0.02, 0.0)] + outer + [end_o, end_i] + inner + [(-0.02, t)]
    pts = ", ".join(f"({x:.4f}, {y:.4f})" for x, y in prof)
    y0 = r.uniform(0.5, 2)
    return (
        'units("mm")\n'
        f"_base = box({f(width)}, {f(base)}, {f(t)}, z0=0) | move({f(width / 2)}, {base / 2 + y0 - 0.0005:.4f}, 0)\n"
        f"_front = extrude2d([{pts}], {f(-width)}, 0) | rot(90, 0, 0) | rot(0, 0, 270) | move(0, {f(y0)}, 0)\n"
        "part = _base | add(_front)\n",
        False,
    )


def fam_gear(r: random.Random) -> tuple[str, bool]:
    z = r.randint(8, 30)
    m = r.uniform(0.8, 2.5)
    return f'units("mm")\npart = gear({z}, m={f(m)}, h={f(r.uniform(3, 10))}, bore={f(m * z * r.uniform(0.1, 0.25))})\n', False


def fam_bolt_circle(r: random.Random) -> tuple[str, bool]:
    big, t = r.uniform(15, 40), r.uniform(3, 8)
    n = r.randint(3, 8)
    rc = big * r.uniform(0.55, 0.75)
    hr = min(rc * math.sin(math.pi / n) * 0.6, (big - rc) * 0.6)
    at = ", ".join(f"({f(rc * math.cos(2 * math.pi * i / n))}, {f(rc * math.sin(2 * math.pi * i / n))}, 0)" for i in range(n))
    return (
        f'units("mm")\npart = cyl({f(big)}, {f(t)}, segs={segs(r)}) | cut(cyl({f(big * 0.3)}, {f(t * 3)}, segs={segs(r)})) '
        f"| cut(cyl({f(hr)}, {f(t * 3)}, segs={segs(r)}), at=[{at}])\n",
        False,
    )


def fam_bracket(r: random.Random) -> tuple[str, bool]:
    a, t, h = r.uniform(20, 50), r.uniform(2, 6), r.uniform(10, 30)
    hr = t * r.uniform(0.5, 1.2)
    return (
        'units("mm")\n'
        f"part = box({f(a)}, {f(a / 2)}, {f(t)}, z0=0) | add(box({f(t)}, {f(a / 2)}, {f(h)}, z0=0) | move({f(a / 2 - t / 2)}, 0, 0)) "
        f"| mirror(x) | cut(cyl({f(hr)}, {f(t * 4)}, segs={segs(r)}, rot=(0, 90, 0), at=({f(a / 2 - t / 2)}, 0, {f(h * 0.6)})))\n",
        False,
    )


def fam_assembly(r: random.Random) -> tuple[str, bool]:
    plate, _ = fam_plate_holes(r)
    nut, _ = fam_thread_nut(r)
    shaft, _ = fam_revolve_shaft(r)
    parts = []
    for name, src in [("plate", plate), ("nut", nut), ("shaft", shaft)]:
        body = src.replace('units("mm")\n', "").replace("part = ", f"{name} = ")
        parts.append(body)
    return 'units("mm")\n' + "".join(parts), True


FAMILIES = [
    ("plate_holes", fam_plate_holes),
    ("counterbore", fam_counterbore),
    ("cross_drill", fam_cross_drill),
    ("tee", fam_tee),
    ("sphere_pocket", fam_sphere_pocket),
    ("torus_groove", fam_torus_groove),
    ("revolve_shaft", fam_revolve_shaft),
    ("oblique_cut", fam_oblique_cut),
    ("bevel", fam_bevel),
    ("shell", fam_shell),
    ("thread_nut", fam_thread_nut),
    ("bent_flange", fam_bent_flange),
    ("gear", fam_gear),
    ("bolt_circle", fam_bolt_circle),
    ("bracket", fam_bracket),
    ("assembly", fam_assembly),
]

# The exact sculta#358 reproductions, always included.
FIXTURES = [
    Program(
        "issue358_nut",
        "fixture",
        'units("mm")\n'
        "_cutter = thread(3.43325, 4.2, 1.25, 7.2) | move(0, 0, -1.25) | add(cyl(3.44325, 9, segs=64, z0=-1.25))\n"
        "part = cyl(7.5, 6.5, segs=6, z0=0) | cut(_cutter)\n",
    ),
    Program(
        "issue358_bend45",
        "fixture",
        'units("mm")\n'
        "_base = box(80, 33.561, 1.5, z0=0) | move(40, 18.023, 0)\n"
        "_front = extrude2d([(-0.02, 0), (0, 0), (0.392, 0.026), (0.776, 0.102), (1.148, 0.228), (1.5, 0.402), "
        "(1.826, 0.62), (2.121, 0.879), (11.849, 10.607), (10.789, 11.667), (1.061, 1.939), (0.913, 1.81), "
        "(0.75, 1.701), (0.574, 1.614), (0.388, 1.551), (0.196, 1.513), (0, 1.5), (-0.02, 1.5)], -80, 0) "
        "| rot(90, 0, 0) | rot(0, 0, 270) | move(0, 1.243, 0)\n"
        "part = _base | add(_front)\n",
    ),
]


def program(seed: int, i: int) -> Program:
    name, fam = FAMILIES[i % len(FAMILIES)]
    src, scene = fam(random.Random(f"{seed}:{i}"))
    return Program(f"p{i:05d}", name, src, scene)


def corpus(seed: int, count: int) -> list[Program]:
    return FIXTURES + [program(seed, i) for i in range(count)]


# --------------------------------------------------------------------------- running and judging


def parse_stamp(text: str) -> dict | None:
    head = text[:8192]
    i = head.find("sculta-check v1")
    if i < 0:
        return None
    line = head[i + len("sculta-check v1") : head.index("'", i)]
    fields, _, fallback = line.partition(" fallback=")
    out: dict = {"fallback": None if fallback in ("", "none") else fallback}
    for kv in fields.split():
        k, _, v = kv.partition("=")
        if "/" in v:
            a, b = v.split("/")
            out[k] = [int(a), int(b)]
        else:
            try:
                out[k] = float(v)
            except ValueError:
                out[k] = v
    return out


def unit_mm(text: str) -> float:
    for line in text.splitlines():
        if line.startswith("#9="):
            for marker, mm in _UNIT_MM:
                if marker in line:
                    return mm
    return 1.0


def export(binary: str, prog: Program, path: Path, env: dict | None = None) -> tuple[bool, str]:
    cmd = [binary, "eval", "--strict", "--out", str(path)]
    if prog.scene:
        cmd.append("--scene")
    try:
        res = subprocess.run(cmd, input=prog.src, text=True, capture_output=True, timeout=120, env=env, check=False)
    except subprocess.TimeoutExpired:
        return False, "timeout"
    return res.returncode == 0, res.stderr.strip()


def occt_judge(path: Path) -> dict:
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.STEPControl import STEPControl_Reader

    reader = STEPControl_Reader()
    if reader.ReadFile(str(path)) != IFSelect_RetDone:
        return {"valid": False, "volume": None, "error": "read failed"}
    reader.TransferRoots()
    shape = reader.OneShape()
    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, props)
    return {"valid": bool(BRepCheck_Analyzer(shape, True).IsValid()), "volume": props.Mass()}


def vol_err(occt_vol: float | None, stamp: dict, mm: float, key: str) -> float | None:
    if occt_vol is None:
        return None
    ref = stamp.get(key, 0.0) * mm**3
    return abs(occt_vol - ref) / max(abs(ref), 1e-12)


def within_chord_bound(occt_vol: float | None, stamp: dict, mm: float) -> bool:
    """True if an analytic B-Rep's volume is as close to its mesh as the mesh's chords allow."""
    if occt_vol is None or "vol_mesh" not in stamp:
        return False
    mesh = stamp["vol_mesh"] * mm**3
    bound = stamp.get("vol_bound", 0.0) * mm**3
    return abs(occt_vol - mesh) <= bound + 1e-6 * abs(mesh)


def judge(job: tuple[Program, str, bool, str | None, str]) -> dict:
    prog, binary, use_occt, unchecked, work = job
    out: dict = {"id": prog.pid, "family": prog.family, "digest": prog.digest}
    path = Path(work) / f"{prog.pid}.step"
    ok, err = export(binary, prog, path)
    if not ok:
        out.update(status="eval_error", error=err.splitlines()[-1][:200] if err else "")
        return out
    text = path.read_text(encoding="utf-8", errors="ignore")
    stamp = parse_stamp(text)
    if stamp is None:
        out.update(status="no_stamp")
        return out
    a_s, n_s = stamp.get("solids", [0, 0])
    a_f, n_f = stamp.get("faces", [0, 0])
    status = "analytic" if a_s == n_s and n_s > 0 else ("partial" if a_s > 0 else "faceted")
    out.update(
        status=status,
        solids=[a_s, n_s],
        faces=[a_f, n_f],
        downgrades=int(stamp.get("downgrades", 0)),
        demoted=int(stamp.get("demoted", 0)),
        fallback=stamp.get("fallback"),
    )
    if use_occt:
        mm = unit_mm(text)
        j = occt_judge(path)
        out["occt_valid"] = j["valid"]
        out["vol_err"] = vol_err(j["volume"], stamp, mm, "vol_brep")
        if out["downgrades"] and unchecked and "check failed" in (out["fallback"] or ""):
            upath = Path(work) / f"{prog.pid}.unchecked.step"
            env = dict(os.environ, SCULTA_STEP_UNCHECKED="1")
            uok, _ = export(unchecked, prog, upath, env)
            if uok:
                utext = upath.read_text(encoding="utf-8", errors="ignore")
                ustamp = parse_stamp(utext) or {}
                uj = occt_judge(upath)
                # The checker was right if OCCT rejects the analytic B-Rep, or if its volume is
                # further from the mesh than the chord sagitta allows.
                out["unchecked_occt_ok"] = bool(uj["valid"] and within_chord_bound(uj["volume"], ustamp, unit_mm(utext)))
        upath = Path(work) / f"{prog.pid}.unchecked.step"
        for p in (path, upath):
            p.unlink(missing_ok=True)
    else:
        path.unlink(missing_ok=True)
    return out


def summarize(results: list[dict], use_occt: bool) -> dict:
    ran = [r for r in results if r["status"] not in ("eval_error", "no_stamp")]
    solids = sum(r["solids"][1] for r in ran)
    a_solids = sum(r["solids"][0] for r in ran)
    faces = sum(r["faces"][1] for r in ran)
    a_faces = sum(r["faces"][0] for r in ran)
    m: dict = {
        "programs": len(results),
        "exported": len(ran),
        "eval_errors": sum(r["status"] == "eval_error" for r in results),
        "no_stamp": sum(r["status"] == "no_stamp" for r in results),
        "solids": solids,
        "analytic_solid_ratio": a_solids / solids if solids else 0.0,
        "analytic_face_ratio": a_faces / faces if faces else 0.0,
        "downgrades": sum(r["downgrades"] for r in ran),
        # Analytic faces demoted to planar facets inside solids that stay analytic.
        "demoted_faces": sum(r.get("demoted", 0) for r in ran),
    }
    reasons: dict[str, int] = {}
    for r in ran:
        if r["fallback"]:
            key = re.sub(r"\d+", "N", r["fallback"].split(": ", 1)[-1])
            reasons[key] = reasons.get(key, 0) + 1
    m["downgrade_reasons"] = dict(sorted(reasons.items(), key=lambda kv: -kv[1]))
    fams: dict[str, list[int]] = {}
    for r in ran:
        s = fams.setdefault(r["family"], [0, 0])
        s[0] += r["solids"][0]
        s[1] += r["solids"][1]
    m["analytic_solid_ratio_by_family"] = {k: round(a / n, 4) if n else 0.0 for k, (a, n) in sorted(fams.items())}
    if use_occt:
        errs = [r["vol_err"] for r in ran if r.get("vol_err") is not None]
        m["occt_invalid"] = sum(not r["occt_valid"] for r in ran)
        m["missed_defects"] = sum(
            r["solids"][0] > 0 and (not r["occt_valid"] or (r.get("vol_err") or 0) > VOL_REL_TOL) for r in ran
        )
        m["vol_err_max"] = max(errs) if errs else 0.0
        m["vol_err_p50"] = statistics.median(errs) if errs else 0.0
        graded = [r for r in ran if "unchecked_occt_ok" in r]
        if graded:
            m["checker_rejections_graded"] = len(graded)
            m["unneeded_downgrades"] = sum(r["unchecked_occt_ok"] for r in graded)
    return m


def gate(results: list[dict], metrics: dict, baseline: dict | None, use_occt: bool) -> list[str]:
    fails: list[str] = []
    by_id = {r["id"]: r for r in results}
    for fx in FIXTURES:
        r = by_id.get(fx.pid)
        if r is None or r["status"] in ("eval_error", "no_stamp"):
            fails.append(f"{fx.pid}: did not export ({r and r.get('error')})")
    nut = by_id.get("issue358_nut")
    if nut and nut.get("status") != "analytic":
        fails.append(f"issue358_nut: expected analytic, got {nut.get('status')} ({nut.get('fallback')})")
    if metrics["no_stamp"]:
        fails.append(f"{metrics['no_stamp']} STEP files carry no sculta-check stamp")
    if use_occt:
        for r in results:
            if r["status"] in ("eval_error", "no_stamp"):
                continue
            if not r["occt_valid"]:
                fails.append(f"{r['id']} ({r['family']}): OCCT BRepCheck invalid ({r['status']})")
            elif r.get("vol_err") is not None and r["vol_err"] > VOL_REL_TOL:
                fails.append(f"{r['id']} ({r['family']}): OCCT volume off stamp by {r['vol_err']:.2e}")
    if baseline:
        base = {p["id"]: p for p in baseline.get("programs", [])}
        for r in results:
            b = base.get(r["id"])
            if not b or b["digest"] != r["digest"]:
                continue
            if b["status"] == "analytic" and r["status"] != "analytic":
                fails.append(f"{r['id']} ({r['family']}): regressed analytic -> {r['status']} ({r.get('fallback')})")
            elif b["status"] in ("analytic", "partial", "faceted") and r["status"] == "eval_error":
                fails.append(f"{r['id']} ({r['family']}): now fails to evaluate: {r.get('error')}")
    return fails


def improvements(results: list[dict], baseline: dict | None) -> list[str]:
    if not baseline:
        return []
    base = {p["id"]: p for p in baseline.get("programs", [])}
    out = []
    for r in results:
        b = base.get(r["id"])
        if b and b["digest"] == r["digest"] and b["status"] != "analytic" and r["status"] == "analytic":
            out.append(f"{r['id']} ({r['family']}): {b['status']} -> analytic")
    return out


def resolve_bin(explicit: str | None) -> str:
    if explicit:
        return explicit
    root = Path(__file__).resolve().parent.parent
    for cand in (root / "target" / "release" / "sculta", root / "target" / "debug" / "sculta"):
        if cand.exists():
            return str(cand)
    found = shutil.which("sculta")
    if found:
        return found
    sys.exit("sculta binary not found: cargo build --release -p sculta-cli, or pass --sculta")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--count", type=int, default=300, help="generated programs (the #358 fixtures are added)")
    ap.add_argument("--sculta", default=None, help="CLI binary (default: target/release/sculta)")
    ap.add_argument("--occt", action="store_true", help="judge every file with OpenCASCADE (needs cadquery-ocp)")
    ap.add_argument("--unchecked", default=None, help="CLI built with --features sculta-core/step-unchecked")
    ap.add_argument("--baseline", type=Path, default=None, help="fail on regressions against this baseline")
    ap.add_argument("--write-baseline", type=Path, default=None, help="write this run as the new baseline")
    ap.add_argument("--metrics-out", type=Path, default=None, help="write summary metrics JSON here")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 2)
    ap.add_argument("--show", type=int, default=None, help="print program N and exit")
    args = ap.parse_args()

    if args.show is not None:
        p = program(args.seed, args.show)
        print(f"# {p.pid} family={p.family} scene={p.scene} digest={p.digest}\n{p.src}", end="")
        return 0

    binary = resolve_bin(args.sculta)
    progs = corpus(args.seed, args.count)
    with tempfile.TemporaryDirectory(prefix="sculta_step_corpus_") as work:
        jobs = [(p, binary, args.occt, args.unchecked, work) for p in progs]
        with ProcessPoolExecutor(max_workers=max(1, args.jobs)) as pool:
            results = list(pool.map(judge, jobs, chunksize=4))

    metrics = summarize(results, args.occt)
    metrics.update(seed=args.seed, count=args.count)
    print(json.dumps(metrics, indent=2))

    baseline = json.loads(args.baseline.read_text()) if args.baseline else None
    if baseline and (baseline.get("seed") != args.seed):
        print(f"WARN: baseline seed {baseline.get('seed')} != run seed {args.seed}; comparing nothing")
        baseline = None
    fails = gate(results, metrics, baseline, args.occt)
    for line in improvements(results, baseline):
        print(f"IMPROVED: {line}")

    if args.metrics_out:
        args.metrics_out.write_text(json.dumps(metrics, indent=2) + "\n")
    if args.write_baseline:
        keep = ("id", "family", "digest", "status", "solids", "faces", "fallback")
        doc = {
            "seed": args.seed,
            "count": args.count,
            "metrics": {k: v for k, v in metrics.items() if k not in ("seed", "count")},
            "programs": [{k: r.get(k) for k in keep} for r in results],
        }
        args.write_baseline.write_text(json.dumps(doc, indent=1) + "\n")
        print(f"wrote baseline {args.write_baseline} ({len(results)} programs)")

    for line in fails[:50]:
        print(f"FAIL: {line}")
    if len(fails) > 50:
        print(f"FAIL: ... and {len(fails) - 50} more")
    print(f"\nSUMMARY: {'PASS' if not fails else f'{len(fails)} FAILURES'}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
