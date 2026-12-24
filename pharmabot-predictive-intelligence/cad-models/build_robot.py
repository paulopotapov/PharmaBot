"""Parametric CAD model of the PharmaBot demonstrator.

Proportions were taken by eye from a product photo of a shelf delivery robot, so this is a
demonstration model, not manufacturer geometry. Units are millimetres, Z is up and the
screen faces +Y.

    python build_robot.py            writes pharmabot.step and pharmabot.glb
"""

from __future__ import annotations

from pathlib import Path

import cadquery as cq
import numpy as np
import trimesh
from trimesh.visual.material import PBRMaterial

OUT = Path(__file__).parent

# name -> (base colour RGBA, metallic, roughness, emissive)
MATERIALS = {
    "shell": ((0.93, 0.94, 0.95, 1), 0.0, 0.32, None),
    "black": ((0.025, 0.027, 0.032, 1), 0.1, 0.38, None),
    "glass": ((0.01, 0.012, 0.016, 1), 0.2, 0.12, None),
    "grey": ((0.42, 0.45, 0.48, 1), 0.3, 0.5, None),
    "metal": ((0.72, 0.74, 0.77, 1), 0.9, 0.3, None),
    "rubber": ((0.05, 0.05, 0.055, 1), 0.0, 0.85, None),
    "led": ((0.1, 0.75, 0.95, 1), 0.0, 0.4, (0.05, 0.75, 1.0)),
    "battery": ((0.55, 0.58, 0.61, 1), 0.2, 0.45, None),
    "copper": ((0.75, 0.42, 0.22, 1), 0.8, 0.35, None),
    "board": ((0.05, 0.3, 0.2, 1), 0.1, 0.6, None),
}


def plan(w: float, d: float, r: float, z: float, h: float, y: float = 0) -> cq.Workplane:
    """Rounded rectangle seen from above, extruded upwards."""
    return cq.Workplane("XY", origin=(0, y, z)).rect(w, d).extrude(h).edges("|Z").fillet(r)


def body() -> cq.Workplane:
    """Deck and front column as one sweep, with the large concave curve between them."""
    side = (
        cq.Workplane("YZ", origin=(-260, 0, 0))
        .moveTo(-240, 292)
        .lineTo(238, 292)
        .spline([(250, 420), (246, 760), (214, 1092)], includeCurrent=True)
        .lineTo(92, 1112)
        .lineTo(100, 520)
        .threePointArc((62, 412), (-50, 366))
        .lineTo(-240, 352)
        .close()
        .extrude(520)
    )
    shape = side.intersect(plan(436, 500, 130, 280, 900))
    return shape.faces(">Z").edges().fillet(16)


def face_plate() -> cq.Workplane:
    """Flat outline of the face with two ears, extruded and rounded."""
    w, h = 158, 88
    outline = (
        cq.Workplane("XZ")
        .moveTo(-w + 40, -h)
        .lineTo(w - 40, -h)
        .threePointArc((w - 11, -h + 12), (w, -h + 42))
        .lineTo(w - 2, 40)
        .lineTo(w - 6, 132)
        .lineTo(w - 82, h)
        .lineTo(-w + 82, h)
        .lineTo(-w + 6, 132)
        .lineTo(-w + 2, 40)
        .lineTo(-w, -h + 42)
        .threePointArc((-w + 11, -h + 12), (-w + 40, -h))
        .close()
        .extrude(-46)
    )
    outline = outline.edges("|Y").edges(">Z").fillet(13)
    return outline.faces(">Y").edges().fillet(12)


def tilt(w: cq.Workplane) -> cq.Workplane:
    """Place head parts: leaned back a little, on top of the column."""
    return w.rotate((0, 0, 0), (1, 0, 0), 14).translate((0, 176, 1178))


def wheel(x: float) -> cq.Workplane:
    tyre = cq.Workplane("YZ", origin=(x - 19, 0, 84)).circle(84).extrude(38).edges().fillet(8)
    return tyre.cut(cq.Workplane("YZ", origin=(x - 30, 0, 84)).circle(56).extrude(60))


def motor(sign: int) -> dict[str, cq.Workplane]:
    x = sign * 178
    hub = cq.Workplane("YZ", origin=(x - 17, 0, 84)).circle(55).extrude(34).edges().fillet(4)
    for k in range(5):  # openings, so that a turning wheel can be seen turning
        a = 2 * np.pi * k / 5
        y, z = 33 * np.cos(a), 84 + 33 * np.sin(a)
        hub = hub.cut(cq.Workplane("YZ", origin=(x - 20, y, z)).circle(11).extrude(40))
    can = (
        cq.Workplane("YZ", origin=(sign * 108 - 42, 0, 84)).circle(42).extrude(84).edges().fillet(5)
    )
    fins = cq.Workplane("YZ", origin=(sign * 108 - 30, 0, 84)).circle(46).extrude(5)
    for k in range(1, 5):
        fins = fins.union(
            cq.Workplane("YZ", origin=(sign * 108 - 30 + 13 * k, 0, 84)).circle(46).extrude(5)
        )
    return {"tyre:rubber": wheel(x), "hub:metal": hub, "stator:copper": fins, "can:metal": can}


def casters() -> dict[str, cq.Workplane]:
    wheels = forks = None
    for x, y in ((-140, 175), (140, 175), (-140, -175), (140, -175)):
        w = cq.Workplane("YZ", origin=(x - 13, y - 12, 32)).circle(32).extrude(26).edges().fillet(5)
        f = (
            cq.Workplane("XY", origin=(x, y, 66))
            .circle(24)
            .extrude(12)
            .union(
                cq.Workplane("XY", origin=(x - 18, y - 6, 28)).box(
                    5, 26, 44, centered=(True, True, False)
                )
            )
            .union(
                cq.Workplane("XY", origin=(x + 18, y - 6, 28)).box(
                    5, 26, 44, centered=(True, True, False)
                )
            )
        )
        wheels = w if wheels is None else wheels.union(w)
        forks = f if forks is None else forks.union(f)
    return {"wheels:rubber": wheels, "forks:metal": forks}


def fan() -> dict[str, cq.Workplane]:
    y, z = 176, 455
    frame = (
        cq.Workplane("XZ", origin=(0, y, z))
        .rect(124, 124)
        .extrude(28)
        .edges("|Y")
        .fillet(12)
        .cut(cq.Workplane("XZ", origin=(0, y + 1, z)).circle(55).extrude(30))
    )
    blades = cq.Workplane("XZ", origin=(0, y - 4, z)).circle(17).extrude(20)
    for k in range(7):
        b = (
            cq.Workplane("XZ", origin=(0, y - 12, z))
            .center(0, 33)
            .rect(20, 40)
            .extrude(3)
            .rotate((0, y - 12, z), (0, y - 12, z + 1), 28)
            .rotate((0, 0, z), (0, 1, z), 360 / 7 * k)
        )
        blades = blades.union(b)
    return {"frame:black": frame, "blades:grey": blades}


def controller() -> dict[str, cq.Workplane]:
    """Motor controller between the two motors: housing, heat sink fins and power connectors."""
    housing = plan(118, 84, 6, 136, 24, y=36).faces(">Z").edges().fillet(2)
    fins = None
    for k in range(9):
        fin = cq.Workplane("XY", origin=(-48 + 12 * k, 36, 160)).box(
            3, 78, 14, centered=(True, True, False)
        )
        fins = fin if fins is None else fins.union(fin)
    plugs = None
    for x in (-36, 0, 36):
        plug = cq.Workplane("XY", origin=(x, 82, 148)).box(22, 12, 14)
        plugs = plug if plugs is None else plugs.union(plug)
    return {"housing:black": housing, "fins:metal": fins, "plugs:copper": plugs}


def build() -> dict[str, dict[str, cq.Workplane]]:
    """part name -> {"solid:material": solid}. Part names are the ids used by the digital twin."""
    base = plan(470, 520, 165, 58, 162)
    base = base.faces(">Z").edges().fillet(22).faces("<Z").edges().fillet(14)
    base = base.cut(plan(420, 470, 145, 40, 162))  # hollow, open at the bottom
    slot = cq.Workplane("XY", origin=(0, 200, 158)).box(330, 200, 34)
    base = base.cut(slot)
    ring = plan(410, 455, 140, 220, 74).cut(plan(380, 425, 125, 210, 100))

    shell = body()
    pocket = (
        cq.Workplane("XZ", origin=(0, 200, 0))
        .center(0, 800)
        .rect(252, 470)
        .extrude(-80)
        .edges("|Y")
        .fillet(26)
    )
    cavity = cq.Workplane("XY", origin=(0, 150, 400)).box(
        250, 76, 620, centered=(True, True, False)
    )
    shell = shell.cut(pocket).cut(cavity)
    screen = pocket.intersect(body().translate((0, -3, 0)))
    screen = screen.cut(cq.Workplane("XY", origin=(0, 150, 800)).box(400, 80, 800))

    spine_h = 790
    spine = (
        cq.Workplane("XZ", origin=(0, -205, 340 + spine_h / 2))
        .rect(350, spine_h)
        .extrude(26)
        .edges("|Y")
        .edges(">Z")
        .fillet(120)
        .edges("|Y")
        .fillet(20)
        .faces("<Y")
        .edges()
        .fillet(9)
    )

    parts: dict[str, dict[str, cq.Workplane]] = {
        "base_shell": {"shell:shell": base, "ring:grey": ring},
        "body_shell": {"shell:shell": shell},
        "screen": {"glass:glass": screen},
        "spine": {"panel:black": spine},
    }
    for i, z in enumerate((440, 612, 784, 956)):
        tray = plan(372, 322, 30, z, 14, y=-52).faces(">Z").edges().fillet(4)
        led = None
        for s in (-1, 1):
            strip = cq.Workplane("XY", origin=(s * 187, -52, z + 7)).box(5, 262, 8)
            led = strip if led is None else led.union(strip)
        parts[f"shelf_{i + 1}"] = {"tray:black": tray, "led:led": led}

    skull = (
        cq.Workplane("XY")
        .box(298, 130, 166)
        .edges("|Y")
        .fillet(38)
        .faces("<Y")
        .edges()
        .fillet(37)
        .translate((0, -50, -1))
    )
    neck = cq.Workplane("XY", origin=(0, 150, 1060)).ellipse(128, 48).extrude(60)
    parts["head"] = {
        "skull:shell": tilt(skull).union(neck),
        "face:black": tilt(face_plate().translate((0, -4, 0))),
    }

    pack = plan(210, 150, 12, 118, 82, y=-120).faces(">Z").edges().fillet(5)
    straps = (
        cq.Workplane("XY", origin=(-55, -120, 118))
        .box(16, 154, 85, centered=(True, True, False))
        .union(
            cq.Workplane("XY", origin=(55, -120, 118)).box(
                16, 154, 85, centered=(True, True, False)
            )
        )
    )
    parts["battery"] = {"pack:battery": pack, "straps:black": straps}
    parts["motor_left"] = motor(-1)
    parts["motor_right"] = motor(1)
    parts["casters"] = casters()
    lidar = cq.Workplane("XY", origin=(0, 165, 128)).circle(44).extrude(20).edges().fillet(3)
    turret = cq.Workplane("XY", origin=(0, 165, 149)).circle(38).extrude(30).edges(">Z").fillet(5)
    parts["lidar"] = {"mount:grey": lidar, "turret:glass": turret}
    parts["fan"] = fan()
    board = cq.Workplane("XY", origin=(0, 168, 620)).box(190, 6, 150)
    for x, z, w, h in (
        (-40, 640, 56, 56),
        (45, 655, 44, 22),
        (45, 615, 44, 30),
        (-50, 575, 60, 14),
    ):
        board = board.union(cq.Workplane("XY", origin=(x, 176, z)).box(w, 12, h))
    parts["computer"] = {"board:board": board}
    parts["controller"] = controller()
    return parts


def to_mesh(shape: cq.Workplane, tolerance: float = 0.6, angle: float = 0.25) -> trimesh.Trimesh:
    """Tessellate face by face with exact surface normals: smooth where the CAD is smooth."""
    vertices, normals, triangles, offset = [], [], [], 0
    for solid in shape.solids().vals():
        solid.mesh(tolerance, angle)
        for face in solid.Faces():
            vs, ts = face.tessellate(tolerance, angle)
            if not ts:
                continue
            pts = np.array([v.toTuple() for v in vs])
            ns = np.array([face.normalAt(v).toTuple() for v in vs])
            vertices.append(pts)
            normals.append(ns)
            triangles.append(np.array(ts) + offset)
            offset += len(pts)
    v, n = np.vstack(vertices) / 1000, np.vstack(normals)
    # Z-up millimetres to the glTF convention: Y-up metres, front along +Z
    swap = np.array([[-1, 0, 0], [0, 0, 1], [0, 1, 0]])
    return trimesh.Trimesh(
        v @ swap.T, np.vstack(triangles), vertex_normals=n @ swap.T, process=False
    )


def main() -> None:
    scene = trimesh.Scene()
    assembly = cq.Assembly(name="pharmabot")
    materials = {}
    for name, (rgba, metallic, roughness, emissive) in MATERIALS.items():
        materials[name] = PBRMaterial(
            name=name,
            baseColorFactor=[round(c * 255) for c in rgba],
            metallicFactor=metallic,
            roughnessFactor=roughness,
            emissiveFactor=emissive,
        )
    total = 0
    for part, solids in build().items():
        sub = cq.Assembly(name=part)
        for key, shape in solids.items():
            solid, material = key.split(":")
            sub.add(shape, name=f"{part}.{solid}", color=cq.Color(*MATERIALS[material][0]))
            mesh = to_mesh(shape)
            mesh.visual = trimesh.visual.TextureVisuals(material=materials[material])
            total += len(mesh.faces)
            scene.add_geometry(mesh, node_name=f"{part}-{solid}", geom_name=f"{part}-{solid}")
        assembly.add(sub, name=part)
    assembly.export(str(OUT / "pharmabot.step"))
    (OUT / "pharmabot.glb").write_bytes(scene.export(file_type="glb", include_normals=True))
    print(f"{total} triangles, {(OUT / 'pharmabot.glb').stat().st_size / 1024:.0f} KB glb")


if __name__ == "__main__":
    main()
