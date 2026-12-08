"""Held-out prop set for the cold-start benchmark (`bench/eval_cold_start.py`).

FROZEN. These 12 props were written and hashed before any model was run against them, so the
set cannot be tuned against model behaviour. `PROPS_SHA256` in `cold_start_props.sha256` is
checked by `eval_cold_start.py --self-test` and before every live run; a mismatch aborts.

None of these props appear in `bench/tasks.py` (the canonical 12), `bench/eval_complex_abc.py`
or `bench/stress_matrix_100.py`. Six are mechanical (booleans, patterns, a swept tube), six are
organic (smooth unions of spheres/ellipsoids, a tangent blend, a tapered curved sweep).

Conventions match `bench/tasks.py`: right-handed Z-up, metres, one watertight solid. Each prop has
a Blender `ref_bpy` body (run after `tasks.HEADER_BPY`) that builds the ground-truth mesh, graded
with `bench/verify.py` (watertight, bbox within max(0.08, 3% diag), Chamfer, IoU >= 0.80).
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

BBox = Tuple[Tuple[float, float, float], Tuple[float, float, float]]

REF_DIR = Path(__file__).resolve().parent / "ref_cold_start"
HASH_FILE = Path(__file__).resolve().parent / "cold_start_props.sha256"


@dataclass(frozen=True)
class Prop:
    id: str
    category: str  # "mechanical" | "organic"
    title: str
    prompt: str
    expected_bbox: BBox
    ref_bpy: str


def _horn_bbox() -> BBox:
    # Centreline c(t) = (1 - cos t, 0, sin t), t in [0, pi/2]; radius r(t) = 0.3 * (1 - t / (pi/2)).
    # The circular section lies in the plane spanned by the in-plane normal n = (cos t, 0, -sin t) and +Y.
    xs, zs, ys = [], [], []
    for i in range(2001):
        t = (math.pi / 2) * i / 2000
        r = 0.3 * (1 - t / (math.pi / 2))
        cx, cz = 1 - math.cos(t), math.sin(t)
        for s in (-1.0, 1.0):
            xs.append(cx + s * r * math.cos(t))
            zs.append(cz - s * r * math.sin(t))
        ys.extend((-r, r))
    r3 = lambda v: round(v, 3)
    return ((r3(min(xs)), r3(min(ys)), r3(min(zs))), (r3(max(xs)), r3(max(ys)), r3(max(zs))))


PROPS: List[Prop] = [
    # ------------------------------------------------------------------ mechanical
    Prop(
        id="hinge_leaf",
        category="mechanical",
        title="Door Hinge Leaf",
        prompt=(
            "Model one leaf of a door hinge as a single solid (Z-up, metres). "
            "A flat leaf plate spans X in [-1.0, 1.0], Y in [0.0, 1.0], Z in [0.0, 0.1]. "
            "Along its Y=0 edge runs a knuckle: a cylinder along the X axis, radius 0.15, axis at Y=0, Z=0.15, spanning X in [-1.0, 1.0], "
            "unioned with the plate. A pin bore of radius 0.06 runs through the full length of the knuckle along its axis. "
            "Three screw through-holes of radius 0.08 go through the plate along Z at (X, Y) = (-0.6, 0.6), (0.0, 0.6) and (0.6, 0.6). "
            "Result: one watertight manifold mesh spanning X in [-1.0, 1.0], Y in [-0.15, 1.0], Z in [0.0, 0.3]."
        ),
        expected_bbox=((-1.0, -0.15, 0.0), (1.0, 1.0, 0.3)),
        ref_bpy="""
plate = box("plate", 2.0, 1.0, 0.1, (0, 0.5, 0.05))
bool_op(plate, cyl("knuckle", 0.15, 2.0, 48, (0, 0, 0.15), rot=(0, math.pi/2, 0)), 'UNION')
bool_op(plate, cyl("pin", 0.06, 2.4, 32, (0, 0, 0.15), rot=(0, math.pi/2, 0)), 'DIFFERENCE')
for x in (-0.6, 0.0, 0.6):
    bool_op(plate, cyl("screw", 0.08, 0.6, 24, (x, 0.6, 0.05)), 'DIFFERENCE')
""",
    ),
    Prop(
        id="open_end_wrench",
        category="mechanical",
        title="Flat Open-End Wrench",
        prompt=(
            "Model a flat open-end wrench as a single solid of uniform thickness 0.1 (Z in [-0.05, 0.05]), Z-up, metres. "
            "Handle: a bar spanning X in [-1.0, 0.6], Y in [-0.12, 0.12]. "
            "Jaw head: a disc of radius 0.35 centred at (X, Y) = (0.8, 0.0). "
            "Ring end: a disc of radius 0.2 centred at (-1.0, 0.0) with a round through-hole of radius 0.1 at the same centre. "
            "The jaw opening is a straight slot of width 0.3 (Y in [-0.15, 0.15]) cut from X=0.75 out through the far end of the head, "
            "leaving two prongs. Union handle, head and ring end into one watertight manifold mesh "
            "spanning X in [-1.2, 1.116], Y in [-0.35, 0.35], Z in [-0.05, 0.05]."
        ),
        expected_bbox=((-1.2, -0.35, -0.05), (1.116, 0.35, 0.05)),
        ref_bpy="""
w = box("handle", 1.6, 0.24, 0.1, (-0.2, 0, 0))
bool_op(w, cyl("head", 0.35, 0.1, 64, (0.8, 0, 0)), 'UNION')
bool_op(w, cyl("ring", 0.2, 0.1, 48, (-1.0, 0, 0)), 'UNION')
bool_op(w, cyl("hole", 0.1, 0.4, 32, (-1.0, 0, 0)), 'DIFFERENCE')
bool_op(w, box("jaw", 0.6, 0.3, 0.4, (1.05, 0, 0)), 'DIFFERENCE')
""",
    ),
    Prop(
        id="chain_link_plate",
        category="mechanical",
        title="Waisted Chain Link Plate",
        prompt=(
            "Model a flat roller-chain side plate as a single solid, thickness 0.12 (Z in [0.0, 0.12]), Z-up, metres. "
            "Outline: a stadium shape made of a rectangle X in [-0.5, 0.5], Y in [-0.3, 0.3] unioned with two discs of radius 0.3 "
            "centred at (X, Y) = (-0.5, 0) and (0.5, 0). "
            "Waist: remove material from both long edges with two cylindrical cuts along Z of radius 0.25 centred at (0, 0.5) and (0, -0.5). "
            "Cut two pin through-holes along Z of radius 0.15 centred at (-0.5, 0) and (0.5, 0). "
            "Result: one watertight manifold mesh spanning X in [-0.8, 0.8], Y in [-0.3, 0.3], Z in [0.0, 0.12]."
        ),
        expected_bbox=((-0.8, -0.3, 0.0), (0.8, 0.3, 0.12)),
        ref_bpy="""
p = box("mid", 1.0, 0.6, 0.12, (0, 0, 0.06))
for x in (-0.5, 0.5):
    bool_op(p, cyl("lobe", 0.3, 0.12, 64, (x, 0, 0.06)), 'UNION')
for y in (-0.5, 0.5):
    bool_op(p, cyl("waist", 0.25, 0.4, 64, (0, y, 0.06)), 'DIFFERENCE')
for x in (-0.5, 0.5):
    bool_op(p, cyl("pin", 0.15, 0.4, 32, (x, 0, 0.06)), 'DIFFERENCE')
""",
    ),
    Prop(
        id="dovetail_slide",
        category="mechanical",
        title="Dovetail Slide Block",
        prompt=(
            "Model a dovetail slide block as a single solid (Z-up, metres). "
            "Block: X in [-1.0, 1.0], Y in [-0.6, 0.6], Z in [0.0, 0.6]. "
            "A dovetail groove runs the full X length along the top face, centred on Y=0: its cross-section (in the YZ plane) is a trapezoid "
            "that is 0.4 wide at the top face (Y in [-0.2, 0.2] at Z=0.6) and widens to 0.7 at its floor (Y in [-0.35, 0.35] at Z=0.3). "
            "Two mounting through-holes of radius 0.1 run along Z from the groove floor to the bottom face at (X, Y) = (-0.7, 0) and (0.7, 0). "
            "Result: one watertight manifold mesh spanning X in [-1.0, 1.0], Y in [-0.6, 0.6], Z in [0.0, 0.6]."
        ),
        expected_bbox=((-1.0, -0.6, 0.0), (1.0, 0.6, 0.6)),
        ref_bpy="""
blk = box("block", 2.0, 1.2, 0.6, (0, 0, 0.3))
bm = bmesh.new()
for x in (-1.2, 1.2):
    for (y, z) in ((-0.2, 0.6), (0.2, 0.6), (-0.35, 0.3), (0.35, 0.3), (-0.15, 0.7), (0.15, 0.7)):
        bm.verts.new((x, y, z))
bmesh.ops.convex_hull(bm, input=bm.verts[:])
groove = make_obj("groove", bm)
bool_op(blk, groove, 'DIFFERENCE')
for x in (-0.7, 0.7):
    bool_op(blk, cyl("hole", 0.1, 1.0, 32, (x, 0, 0.3)), 'DIFFERENCE')
""",
    ),
    Prop(
        id="vent_grille",
        category="mechanical",
        title="Slotted Vent Grille",
        prompt=(
            "Model a flat vent grille plate as a single solid (Z-up, metres). "
            "Plate: X in [-1.2, 1.2], Y in [-0.8, 0.8], Z in [0.0, 0.08]. "
            "Cut 5 rectangular through-slots, each 0.16 wide in X and spanning Y in [-0.5, 0.5], centred at X = -0.8, -0.4, 0.0, 0.4 and 0.8. "
            "Cut 4 round mounting through-holes of radius 0.07 at (X, Y) = (±1.05, ±0.65). "
            "Result: one watertight manifold mesh spanning X in [-1.2, 1.2], Y in [-0.8, 0.8], Z in [0.0, 0.08]."
        ),
        expected_bbox=((-1.2, -0.8, 0.0), (1.2, 0.8, 0.08)),
        ref_bpy="""
g = box("plate", 2.4, 1.6, 0.08, (0, 0, 0.04))
for x in (-0.8, -0.4, 0.0, 0.4, 0.8):
    bool_op(g, box("slot", 0.16, 1.0, 0.3, (x, 0, 0.04)), 'DIFFERENCE')
for x in (-1.05, 1.05):
    for y in (-0.65, 0.65):
        bool_op(g, cyl("hole", 0.07, 0.3, 24, (x, y, 0.04)), 'DIFFERENCE')
""",
    ),
    Prop(
        id="pipe_elbow",
        category="mechanical",
        title="Hollow 90-Degree Pipe Elbow",
        prompt=(
            "Model a hollow 90-degree pipe elbow as a single solid (Z-up, metres). "
            "Its centreline is a quarter circle of radius 1.0 in the XY plane (Z=0), centred on the origin, running from (1, 0, 0) "
            "(where the pipe points along +Y) to (0, 1, 0) (where the pipe points along -X). "
            "The pipe has outer radius 0.25 and inner bore radius 0.18 along its whole length; both ends are open, flat and perpendicular "
            "to the centreline. Result: one watertight manifold mesh spanning X in [0.0, 1.25], Y in [0.0, 1.25], Z in [-0.25, 0.25]."
        ),
        expected_bbox=((0.0, 0.0, -0.25), (1.25, 1.25, 0.25)),
        ref_bpy="""
bm = bmesh.new()
n_arc, n_ring = 48, 32
outer, inner = [], []
for i in range(n_arc + 1):
    t = (math.pi / 2) * i / n_arc
    c = Vector((math.cos(t), math.sin(t), 0.0))
    radial = Vector((math.cos(t), math.sin(t), 0.0))
    up = Vector((0.0, 0.0, 1.0))
    ro, ri = [], []
    for j in range(n_ring):
        a = 2 * math.pi * j / n_ring
        d = radial * math.cos(a) + up * math.sin(a)
        ro.append(bm.verts.new(c + d * 0.25))
        ri.append(bm.verts.new(c + d * 0.18))
    outer.append(ro); inner.append(ri)
for i in range(n_arc):
    for j in range(n_ring):
        jn = (j + 1) % n_ring
        bm.faces.new((outer[i][j], outer[i][jn], outer[i+1][jn], outer[i+1][j]))
        bm.faces.new((inner[i][j], inner[i+1][j], inner[i+1][jn], inner[i][jn]))
for j in range(n_ring):
    jn = (j + 1) % n_ring
    bm.faces.new((outer[0][j], inner[0][j], inner[0][jn], outer[0][jn]))
    bm.faces.new((outer[-1][j], outer[-1][jn], inner[-1][jn], inner[-1][j]))
bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
make_obj("elbow", bm)
""",
    ),
    # ------------------------------------------------------------------ organic
    Prop(
        id="snowman",
        category="organic",
        title="Three-Ball Snowman",
        prompt=(
            "Model a snowman as a single solid (Z-up, metres), centred on the Z axis and standing on Z=0. "
            "Three spheres unioned together: bottom radius 0.5 centred at (0, 0, 0.5); middle radius 0.35 centred at (0, 0, 1.3); "
            "head radius 0.22 centred at (0, 0, 1.85). A carrot nose: a cone along +X with base radius 0.05 at X=0.15 and its tip at X=0.42, "
            "on the axis Y=0, Z=1.85, unioned with the head. "
            "Result: one watertight manifold mesh spanning X in [-0.5, 0.5], Y in [-0.5, 0.5], Z in [0.0, 2.07]."
        ),
        expected_bbox=((-0.5, -0.5, 0.0), (0.5, 0.5, 2.07)),
        ref_bpy="""
s = sphere("bottom", 0.5, 48, 24, (0, 0, 0.5))
bool_op(s, sphere("middle", 0.35, 48, 24, (0, 0, 1.3)), 'UNION')
bool_op(s, sphere("head", 0.22, 48, 24, (0, 0, 1.85)), 'UNION')
bm = bmesh.new()
ring = [bm.verts.new((0.15, 0.05 * math.cos(2*math.pi*j/24), 1.85 + 0.05 * math.sin(2*math.pi*j/24))) for j in range(24)]
tipv = bm.verts.new((0.42, 0, 1.85))
bm.faces.new(ring[::-1])
for j in range(24):
    bm.faces.new((ring[j], ring[(j + 1) % 24], tipv))
bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
bool_op(s, make_obj("nose", bm), 'UNION')
""",
    ),
    Prop(
        id="mushroom",
        category="organic",
        title="Toadstool Mushroom",
        prompt=(
            "Model a mushroom as a single solid (Z-up, metres), rotationally symmetric about the Z axis and standing on Z=0. "
            "Stem: a tapered round stem with radius 0.25 at Z=0 narrowing linearly to radius 0.18 at Z=0.8. "
            "Cap: the upper half of an ellipsoid with horizontal semi-axes 0.7 and vertical semi-axis 0.45, its flat underside at Z=0.75 "
            "(so the cap spans Z in [0.75, 1.2]), unioned with the stem. "
            "Result: one watertight manifold mesh spanning X in [-0.7, 0.7], Y in [-0.7, 0.7], Z in [0.0, 1.2]."
        ),
        expected_bbox=((-0.7, -0.7, 0.0), (0.7, 0.7, 1.2)),
        ref_bpy="""
r_join = 0.25 - 0.07 * (0.75 / 0.8)
profile = [(0.25, 0.0), (r_join, 0.75), (0.7, 0.75)]
for k in range(1, 24):
    a = (math.pi / 2) * k / 24
    profile.append((0.7 * math.cos(a), 0.75 + 0.45 * math.sin(a)))
bm = bmesh.new()
segs = 64
v_bot = bm.verts.new((0, 0, 0.0))
v_top = bm.verts.new((0, 0, 1.2))
rings = [[bm.verts.new((r * math.cos(2*math.pi*j/segs), r * math.sin(2*math.pi*j/segs), z)) for j in range(segs)] for r, z in profile]
for j in range(segs):
    jn = (j + 1) % segs
    bm.faces.new((v_bot, rings[0][jn], rings[0][j]))
    bm.faces.new((v_top, rings[-1][j], rings[-1][jn]))
for i in range(len(rings) - 1):
    for j in range(segs):
        jn = (j + 1) % segs
        bm.faces.new((rings[i][j], rings[i][jn], rings[i+1][jn], rings[i+1][j]))
bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
make_obj("mushroom", bm)
""",
    ),
    Prop(
        id="teardrop",
        category="organic",
        title="Teardrop",
        prompt=(
            "Model a teardrop as a single solid (Z-up, metres), rotationally symmetric about the Z axis. "
            "The round bottom is a sphere of radius 0.5 centred at (0, 0, 0.5); the top tapers to a sharp point at (0, 0, 1.6). "
            "The tapered part is a straight-sided cone whose surface is tangent to the sphere, so sphere and cone meet without a crease. "
            "Result: one watertight manifold mesh spanning X in [-0.5, 0.5], Y in [-0.5, 0.5], Z in [0.0, 1.6]."
        ),
        expected_bbox=((-0.5, -0.5, 0.0), (0.5, 0.5, 1.6)),
        ref_bpy="""
R, cz, tip = 0.5, 0.5, 1.6
d = tip - cz
a_t = math.asin(R / d)          # tangent point latitude above the equator
profile = []
n = 40
lat0, lat1 = -math.pi / 2, a_t
for k in range(1, n + 1):
    lat = lat0 + (lat1 - lat0) * k / n
    profile.append((R * math.cos(lat), cz + R * math.sin(lat)))
bm = bmesh.new()
segs = 64
v_bot = bm.verts.new((0, 0, 0.0))
v_top = bm.verts.new((0, 0, tip))
rings = [[bm.verts.new((r * math.cos(2*math.pi*j/segs), r * math.sin(2*math.pi*j/segs), z)) for j in range(segs)] for r, z in profile]
for j in range(segs):
    jn = (j + 1) % segs
    bm.faces.new((v_bot, rings[0][jn], rings[0][j]))
    bm.faces.new((v_top, rings[-1][j], rings[-1][jn]))
for i in range(len(rings) - 1):
    for j in range(segs):
        jn = (j + 1) % segs
        bm.faces.new((rings[i][j], rings[i][jn], rings[i+1][jn], rings[i+1][j]))
bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
make_obj("teardrop", bm)
""",
    ),
    Prop(
        id="cactus",
        category="organic",
        title="Saguaro Cactus",
        prompt=(
            "Model a saguaro cactus as a single solid (Z-up, metres), standing on Z=0 in the XZ plane (Y=0 is its mid-plane). "
            "Trunk: a vertical round column of radius 0.25 on the Z axis from Z=0 (flat bottom) up to Z=1.8, capped by a hemisphere "
            "(top at Z=2.05). "
            "Right arm (radius 0.15): a horizontal round segment along +X at Z=0.8 from the trunk axis to X=0.6, a sphere of radius 0.15 "
            "at the elbow (0.6, 0, 0.8), then a vertical segment from Z=0.8 up to Z=1.4 at X=0.6, capped by a hemisphere (top at Z=1.55). "
            "Left arm (radius 0.15): a horizontal segment along -X at Z=1.1 from the trunk axis to X=-0.55, a sphere of radius 0.15 at "
            "(-0.55, 0, 1.1), then a vertical segment up to Z=1.6 at X=-0.55, capped by a hemisphere (top at Z=1.75). "
            "Union everything into one watertight manifold mesh spanning X in [-0.7, 0.75], Y in [-0.25, 0.25], Z in [0.0, 2.05]."
        ),
        expected_bbox=((-0.7, -0.25, 0.0), (0.75, 0.25, 2.05)),
        ref_bpy="""
# Cylinders are 0.3% thinner than the spheres capping them so no two surfaces are exactly tangent.
c = cyl("trunk", 0.2492, 1.8, 48, (0, 0, 0.9))
bool_op(c, sphere("trunk_top", 0.25, 40, 20, (0, 0, 1.8)), 'UNION')
for (xe, ze, ztop) in ((0.6, 0.8, 1.4), (-0.55, 1.1, 1.6)):
    bool_op(c, cyl("arm_h", 0.1495, abs(xe), 32, (xe / 2, 0, ze), rot=(0, math.pi/2, 0)), 'UNION')
    bool_op(c, sphere("elbow", 0.15, 28, 14, (xe, 0, ze)), 'UNION')
    bool_op(c, cyl("arm_v", 0.1495, ztop - ze, 32, (xe, 0, (ze + ztop) / 2)), 'UNION')
    bool_op(c, sphere("arm_top", 0.15, 28, 14, (xe, 0, ztop)), 'UNION')
""",
    ),
    Prop(
        id="rubber_duck",
        category="organic",
        title="Rubber Duck",
        prompt=(
            "Model a simple rubber duck as a single solid (Z-up, metres), facing +X, symmetric about Y=0. "
            "Body: an ellipsoid centred at (0, 0, 0.35) with semi-axes 0.6 (X), 0.42 (Y), 0.35 (Z), so it rests on Z=0. "
            "Head: a sphere of radius 0.28 centred at (0.35, 0, 0.85). "
            "Beak: a flattened ellipsoid centred at (0.68, 0, 0.82) with semi-axes 0.14 (X), 0.1 (Y), 0.05 (Z). "
            "Union body, head and beak into one watertight manifold mesh spanning X in [-0.6, 0.82], Y in [-0.42, 0.42], Z in [0.0, 1.13]."
        ),
        expected_bbox=((-0.6, -0.42, 0.0), (0.82, 0.42, 1.13)),
        ref_bpy="""
def ellipsoid(name, rx, ry, rz, loc):
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=48, v_segments=24, radius=1.0,
                              matrix=Matrix.Translation(loc) @ Matrix.Diagonal((rx, ry, rz, 1.0)))
    return make_obj(name, bm)
d = ellipsoid("body", 0.6, 0.42, 0.35, (0, 0, 0.35))
bool_op(d, sphere("head", 0.28, 48, 24, (0.35, 0, 0.85)), 'UNION')
bool_op(d, ellipsoid("beak", 0.14, 0.1, 0.05, (0.68, 0, 0.82)), 'UNION')
""",
    ),
    Prop(
        id="curved_horn",
        category="organic",
        title="Tapered Curved Horn",
        prompt=(
            "Model a curved horn as a single solid (Z-up, metres). Its centreline is a quarter circle of radius 1.0 in the XZ plane "
            "(Y=0), centred at (1, 0, 0), starting at the origin pointing straight up (+Z) and ending at (1, 0, 1) pointing along +X. "
            "The cross-section is a circle perpendicular to the centreline whose radius tapers linearly with arc length from 0.3 at the "
            "base to 0 at the tip, so the horn ends in a sharp point at (1, 0, 1). The base is a flat disc of radius 0.3 in the plane Z=0. "
            "Result: one watertight manifold mesh spanning about X in [-0.3, 1.0], Y in [-0.3, 0.3], Z in [0.0, 1.02]."
        ),
        expected_bbox=_horn_bbox(),
        ref_bpy="""
bm = bmesh.new()
n_arc, n_ring = 64, 32
rings = []
for i in range(n_arc):
    t = (math.pi / 2) * i / n_arc
    r = 0.3 * (1 - t / (math.pi / 2))
    c = Vector((1 - math.cos(t), 0.0, math.sin(t)))
    nrm = Vector((math.cos(t), 0.0, -math.sin(t)))
    yax = Vector((0.0, 1.0, 0.0))
    rings.append([bm.verts.new(c + (nrm * math.cos(2*math.pi*j/n_ring) + yax * math.sin(2*math.pi*j/n_ring)) * r) for j in range(n_ring)])
tipv = bm.verts.new((1.0, 0.0, 1.0))
base_c = bm.verts.new((0.0, 0.0, 0.0))
for j in range(n_ring):
    jn = (j + 1) % n_ring
    bm.faces.new((base_c, rings[0][jn], rings[0][j]))
    bm.faces.new((rings[-1][j], rings[-1][jn], tipv))
for i in range(n_arc - 1):
    for j in range(n_ring):
        jn = (j + 1) % n_ring
        bm.faces.new((rings[i][j], rings[i][jn], rings[i+1][jn], rings[i+1][j]))
bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
make_obj("horn", bm)
""",
    ),
]

PROP_BY_ID: Dict[str, Prop] = {p.id: p for p in PROPS}


def props_digest() -> str:
    """SHA-256 over the canonical JSON of every graded field (id, category, prompt, bbox, reference)."""
    canon = [
        {
            "id": p.id,
            "category": p.category,
            "title": p.title,
            "prompt": p.prompt,
            "expected_bbox": [list(p.expected_bbox[0]), list(p.expected_bbox[1])],
            "ref_bpy": p.ref_bpy,
        }
        for p in PROPS
    ]
    blob = json.dumps(canon, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def committed_digest() -> str:
    return HASH_FILE.read_text().split()[0].strip()


# Sphere booleans leave sub-micron slivers and concave n-gons that collapse into non-manifold edges once
# written as float32 glTF. Weld near-duplicates, drop degenerate faces and triangulate inside Blender first.
TRIANGULATE = """
for _o in list(bpy.data.objects):
    if _o.type == 'MESH':
        _bm = bmesh.new(); _bm.from_mesh(_o.data)
        bmesh.ops.remove_doubles(_bm, verts=_bm.verts[:], dist=1e-5)
        bmesh.ops.dissolve_degenerate(_bm, edges=_bm.edges[:], dist=1e-5)
        bmesh.ops.triangulate(_bm, faces=_bm.faces[:], quad_method='BEAUTY', ngon_method='BEAUTY')
        _bm.to_mesh(_o.data); _bm.free()
"""


def generate_reference_meshes(force: bool = False) -> None:
    import os
    import subprocess
    import tempfile

    from tasks import BLENDER_BIN, EXPORT_FOOTER, HEADER_BPY

    REF_DIR.mkdir(parents=True, exist_ok=True)
    for p in PROPS:
        out = REF_DIR / f"{p.id}.glb"
        if out.exists() and not force:
            continue
        script = f"OUT_PATH = {str(out)!r}\n" + HEADER_BPY + p.ref_bpy + TRIANGULATE + EXPORT_FOOTER
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
            f.write(script)
            sp = f.name
        try:
            r = subprocess.run(
                [BLENDER_BIN, "--background", "--factory-startup", "--python-exit-code", "1", "--python", sp],
                capture_output=True, text=True, timeout=60,
            )
            if r.returncode != 0 or not out.exists():
                raise RuntimeError(f"Failed ref {p.id}: {(r.stderr or r.stdout)[-800:]}")
            print(f"[REF OK] {p.id:18s} -> {out.stat().st_size:7d} bytes")
        finally:
            os.unlink(sp)


if __name__ == "__main__":
    import sys

    if "--digest" in sys.argv:
        print(props_digest())
    else:
        generate_reference_meshes(force="--force" in sys.argv)
