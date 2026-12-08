"""Hand-written Sculta-Pipe solutions for the held-out cold-start props.

Written AFTER the prop set was frozen (see `cold_start_props.sha256`) and never shown to any model.
`eval_cold_start.py --self-test` uses them to (a) drive the scripted, offline episodes and (b) report
whether Sculta can express each prop at all, so a lost prop can be read as "the agent did not find it"
rather than "the engine cannot do it".
"""

ORACLES = {
    "hinge_leaf": """\
leaf = box(2.0, 1.0, 0.1, at=(0, 0.5, 0.05))
  | add(cyl(0.15, 2.0, segs=48, axis=x), at=(0, 0, 0.15))
  | cut(cyl(0.06, 2.4, axis=x), at=(0, 0, 0.15))
  | cut(cyl(0.08, 0.6), at=[(-0.6, 0.6, 0.05), (0, 0.6, 0.05), (0.6, 0.6, 0.05)])""",
    "open_end_wrench": """\
wrench = box(1.6, 0.24, 0.1, at=(-0.2, 0, 0))
  | add(cyl(0.35, 0.1, segs=64), at=(0.8, 0, 0))
  | add(cyl(0.2, 0.1, segs=48), at=(-1.0, 0, 0))
  | cut(cyl(0.1, 0.4), at=(-1.0, 0, 0))
  | cut(box(0.6, 0.3, 0.4), at=(1.05, 0, 0))""",
    "chain_link_plate": """\
link = box(1.0, 0.6, 0.12)
  | add(cyl(0.3, 0.12, segs=64), at=[(-0.5, 0, 0), (0.5, 0, 0)])
  | cut(cyl(0.25, 0.4, segs=64), at=[(0, 0.5, 0), (0, -0.5, 0)])
  | cut(cyl(0.15, 0.4), at=[(-0.5, 0, 0), (0.5, 0, 0)])
  | move(0, 0, 0.06)""",
    "dovetail_slide": """\
slide = extrude2d([(-0.6,0), (0.6,0), (0.6,0.6), (0.2,0.6), (0.35,0.3), (-0.35,0.3), (-0.2,0.6), (-0.6,0.6)], -1, 1)
  | rot(90, 0, 90)
  | cut(cyl(0.1, 1.0), at=[(-0.7, 0, 0.3), (0.7, 0, 0.3)])""",
    "vent_grille": """\
plate = box(2.4, 1.6, 0.08, z0=0)
  | cut(box(0.16, 1.0, 0.3), at=[(-0.8 + 0.4*i, 0, 0.04) for i in range(5)])
  | cut(cyl(0.07, 0.3), at=[(-1.05, -0.65, 0.04), (-1.05, 0.65, 0.04), (1.05, -0.65, 0.04), (1.05, 0.65, 0.04)])""",
    "pipe_elbow": """\
_bore = tube([(cos(pi/2*(i-2)/32), sin(pi/2*(i-2)/32), 0) for i in range(37)], r=0.18)
elbow = tube([(cos(pi/2*i/32), sin(pi/2*i/32), 0) for i in range(33)], r=0.25) | cut(_bore)""",
    "snowman": """\
snowman = sphere(0.5, at=(0, 0, 0.5))
  | add(sphere(0.35), at=(0, 0, 1.3))
  | add(sphere(0.22), at=(0, 0, 1.85))
  | add(cone(0.05, 0, 0.27, rot=(0, 90, 0)), at=(0.285, 0, 1.85))""",
    "mushroom": """\
_cap = sphere(0.7, segs=64) | scale(1, 1, 0.45/0.7) | intersect(box(2, 2, 1, at=(0, 0, 0.5))) | move(0, 0, 0.75)
mushroom = cone(0.25, 0.18, 0.8, segs=64, z0=0) | add(_cap)""",
    "teardrop": """\
zt = 0.5 + 0.25/1.1
rt = 0.5*sqrt(1 - (0.5/1.1)*(0.5/1.1))
drop = sphere(0.5, segs=64, at=(0, 0, 0.5)) | add(cone(rt, 0, 1.6 - zt, segs=64, z0=zt))""",
    "cactus": """\
cactus = cyl(0.25, 1.8, z0=0)
  | add(sphere(0.25), at=(0, 0, 1.8))
  | add(cyl(0.15, 0.6, axis=x), at=(0.3, 0, 0.8))
  | add(sphere(0.15), at=[(0.6, 0, 0.8), (0.6, 0, 1.4)])
  | add(cyl(0.15, 0.6), at=(0.6, 0, 1.1))
  | add(cyl(0.15, 0.55, axis=x), at=(-0.275, 0, 1.1))
  | add(sphere(0.15), at=[(-0.55, 0, 1.1), (-0.55, 0, 1.6)])
  | add(cyl(0.15, 0.5), at=(-0.55, 0, 1.35))""",
    "rubber_duck": """\
duck = sphere(1, segs=48) | scale(0.6, 0.42, 0.35) | move(0, 0, 0.35)
  | add(sphere(0.28, segs=48), at=(0.35, 0, 0.85))
  | add(sphere(1, segs=32) | scale(0.14, 0.1, 0.05), at=(0.68, 0, 0.82))""",
    "curved_horn": """\
horn = sweep([(0.3*cos(2*pi*j/32), 0.3*sin(2*pi*j/32)) for j in range(32)],
             [(1 - cos(pi/2*i/48), 0, sin(pi/2*i/48)) for i in range(49)], scale_end=0.01)""",
}
