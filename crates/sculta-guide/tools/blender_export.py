"""Export a Blender scene for sculta-guide: meshes, objects, camera and style.

    blender -b scene.blend --python blender_export.py -- OUT_DIR [--scene NAME] [--camera NAME]
                                                               [--collection NAME ...]

Writes OUT_DIR/scene.json, OUT_DIR/camera.json, OUT_DIR/style.json and OUT_DIR/meshes/*.obj, then:

    sculta-guide OUT_DIR/scene.json --camera OUT_DIR/camera.json --style OUT_DIR/style.json --out picture.png

- Objects: the scene's mesh objects that render (or only those in the named collections). Each mesh is
  written once, in local coordinates, as Blender triangulates it, with its corner normals; objects with
  modifiers are written from their evaluated mesh. An object's group is its first collection's name.
- Looks: a toon material (an Emission shader fed by a ColorRamp, with a Dot Product node giving the light)
  becomes three bands with their stops and light; an Emission shader alone a flat colour; anything else
  bands of its base colour.
- Camera: the scene camera (or the named one), at the scene's resolution.
- Style: the crease angle, the film filter size and line widths from the view layer's Freestyle line sets
  (a set selecting creases only gives the crease width). Objects that the first line set leaves out by
  collection draw no lines.
"""

import json
import math
import os
import sys

import bpy
from mathutils import Vector


def parse_args(argv):
    args = argv[argv.index("--") + 1:] if "--" in argv else []
    if not args:
        raise SystemExit(__doc__)
    opts = {"out": args[0], "scene": None, "camera": None, "collections": []}
    i = 1
    while i < len(args):
        key = args[i].lstrip("-")
        if key not in ("scene", "camera", "collection") or i + 1 >= len(args):
            raise SystemExit(f"unknown or incomplete option {args[i]}\n{__doc__}")
        if key == "collection":
            opts["collections"].append(args[i + 1])
        else:
            opts[key] = args[i + 1]
        i += 2
    return opts


def linear_to_srgb(c):
    c = min(max(c, 0.0), 1.0)
    return c * 12.92 if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055


def write_obj(path, me):
    """Positions, Blender's triangles and their corner normals, as OBJ."""
    me.calc_loop_triangles()
    cn = me.corner_normals
    nidx, normals, faces = {}, [], []
    for t in me.loop_triangles:
        corner = []
        for vi, li in zip(t.vertices, t.loops):
            n = cn[li].vector
            key = (round(n.x, 7), round(n.y, 7), round(n.z, 7))
            k = nidx.get(key)
            if k is None:
                k = nidx[key] = len(normals) + 1
                normals.append(key)
            corner.append(f"{vi + 1}//{k}")
        faces.append("f " + " ".join(corner) + "\n")
    with open(path, "w") as fh:
        fh.writelines(f"v {v.co.x:.9g} {v.co.y:.9g} {v.co.z:.9g}\n" for v in me.vertices)
        fh.writelines(f"vn {x} {y} {z}\n" for x, y, z in normals)
        fh.writelines(faces)
    return len(me.loop_triangles)


def look_of(ob):
    """The object's first material as a sculta-guide look."""
    m = ob.material_slots[0].material if ob.material_slots else None
    if m is None:
        return {}
    if not m.use_nodes:
        return {"color": [linear_to_srgb(c) for c in m.diffuse_color[:3]]}
    nodes = m.node_tree.nodes
    ramp = next((n for n in nodes if n.type == "VALTORGB"), None)
    if ramp is not None:
        els = ramp.color_ramp.elements
        bands = [list(e.color[:3]) for e in els][:3]
        bands += [bands[-1]] * (3 - len(bands))
        look = {"bands": bands}
        if len(els) >= 3:
            look["band_edges"] = [els[1].position, els[2].position]
        dot = next((n for n in nodes if n.type == "VECT_MATH" and n.operation == "DOT_PRODUCT"), None)
        if dot is not None:
            look["light"] = list(dot.inputs[1].default_value)
        return look
    emission = next((n for n in nodes if n.type == "EMISSION"), None)
    if emission is not None:
        s = emission.inputs["Strength"].default_value
        return {"flat": [c * s for c in emission.inputs["Color"].default_value[:3]]}
    bsdf = next((n for n in nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is not None:
        return {"color": [linear_to_srgb(c) for c in bsdf.inputs["Base Color"].default_value[:3]]}
    return {}


def camera_json(cam, scene, dg):
    rx = scene.render.resolution_x * scene.render.resolution_percentage // 100
    ry = scene.render.resolution_y * scene.render.resolution_percentage // 100
    mw = cam.evaluated_get(dg).matrix_world
    eye = mw.translation
    fwd = (mw.to_3x3() @ Vector((0, 0, -1))).normalized()
    up = (mw.to_3x3() @ Vector((0, 1, 0))).normalized()
    cd = cam.data
    if abs(cd.shift_x) > 1e-9 or abs(cd.shift_y) > 1e-9:
        raise SystemExit("camera shift is not supported")
    out = {"eye": list(eye), "target": list(eye + fwd), "up": list(up), "width": rx, "height": ry}
    fit = cd.sensor_fit if cd.sensor_fit != "AUTO" else ("HORIZONTAL" if rx >= ry else "VERTICAL")
    k = ry / rx if fit == "HORIZONTAL" else 1.0
    if cd.type == "ORTHO":
        out["ortho_height"] = cd.ortho_scale * k
    elif cd.type == "PERSP":
        sensor = cd.sensor_height if fit == "VERTICAL" else cd.sensor_width
        out["fov_y_degrees"] = math.degrees(2 * math.atan(sensor * k / (2 * cd.lens)))
    else:
        raise SystemExit(f"{cd.type} cameras are not supported")
    return out


def main():
    opts = parse_args(sys.argv)
    scene = bpy.data.scenes[opts["scene"]] if opts["scene"] else bpy.context.scene
    view_layer = scene.view_layers[0]
    with bpy.context.temp_override(scene=scene, view_layer=view_layer):
        dg = bpy.context.evaluated_depsgraph_get()
        dg.update()  # matrices are stale until the scene is evaluated
    cam = bpy.data.objects[opts["camera"]] if opts["camera"] else scene.camera
    if cam is None:
        raise SystemExit("the scene has no camera")
    out = opts["out"]
    os.makedirs(os.path.join(out, "meshes"), exist_ok=True)

    if opts["collections"]:
        cols = [bpy.data.collections[n] for n in opts["collections"]]
        candidates = {o for c in cols for o in c.all_objects}
    else:
        candidates = set(scene.objects)
    fs = view_layer.freestyle_settings
    linesets = list(fs.linesets) if scene.render.use_freestyle else []
    no_lines = set()
    if linesets and linesets[0].select_by_collection and linesets[0].collection is not None:
        members = {o.name for o in linesets[0].collection.all_objects}
        exclusive = linesets[0].collection_negation == "EXCLUSIVE"
        no_lines = {o.name for o in candidates if (o.name in members) == exclusive}

    mesh_paths, shared, objects = [], {}, []
    for ob in sorted(candidates, key=lambda o: o.name):
        if ob.type != "MESH" or ob.hide_render:
            continue
        if ob.modifiers:
            ev = ob.evaluated_get(dg)
            me = ev.to_mesh()
            key = None
        else:
            me, key = ob.data, ob.data.name
        if key is None or key not in shared:
            path = f"meshes/m{len(mesh_paths):04d}.obj"
            write_obj(os.path.join(out, path), me)
            mesh_paths.append(path)
            if key is not None:
                shared[key] = len(mesh_paths) - 1
        index = shared[key] if key is not None else len(mesh_paths) - 1
        if key is None:
            ob.evaluated_get(dg).to_mesh_clear()
        mw = ob.evaluated_get(dg).matrix_world
        entry = {"name": ob.name, "mesh": index, "matrix": [mw[r][c] for r in range(4) for c in range(4)]}
        if ob.users_collection:
            entry["group"] = ob.users_collection[0].name
        look = look_of(ob)
        if look:
            entry["look"] = look
        objects.append(entry)

    style = {"crease_angle_deg": math.degrees(fs.crease_angle), "filter_radius_px": scene.render.filter_size}
    if linesets:
        lt = scene.render.line_thickness if scene.render.line_thickness_mode == "ABSOLUTE" else 1.0
        style["line_px"] = linesets[0].linestyle.thickness * lt
        crease_only = next((ls for ls in linesets if ls.select_crease and not ls.select_silhouette and not ls.select_border), None)
        style["crease_px"] = (crease_only or linesets[0]).linestyle.thickness * lt
    if no_lines:
        style["passes"] = [{"no_lines": sorted(no_lines)}]  # its picture goes to --out

    with open(os.path.join(out, "scene.json"), "w") as f:
        json.dump({"meshes": mesh_paths, "objects": objects}, f, indent=1)
    with open(os.path.join(out, "camera.json"), "w") as f:
        json.dump(camera_json(cam, scene, dg), f, indent=1)
    with open(os.path.join(out, "style.json"), "w") as f:
        json.dump(style, f, indent=1)
    print(f"sculta-guide export: {len(objects)} objects, {len(mesh_paths)} meshes -> {out}")


main()
