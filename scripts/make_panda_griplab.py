#!/usr/bin/env python3
"""Build assets/panda/ from DeepMind's MuJoCo Menagerie Franka Emika Panda (franka_emika_panda, Apache-2.0).

    git clone --depth 1 https://github.com/google-deepmind/mujoco_menagerie /tmp/menagerie
    python3 scripts/make_panda_griplab.py --src /tmp/menagerie/franka_emika_panda

Derivation (the kinematic tree, inertials, joint ranges, visual meshes, materials, fingertip pads,
finger tendon and finger equality of upstream ``panda.xml`` are kept as they are):

* visual meshes: the upstream OBJ submeshes are re-encoded as binary STL (same triangles, float32), which
  cuts the page download from 33 MB to ~7 MB. Upstream collision meshes the scene does not use are dropped;
* gripper-only collisions (hand + both fingers + their fingertip pads), arm links contype/conaffinity 0;
* gravity compensation on every body, upstream joint PD gains as position servos with the Panda's joint
  torque limits (87 N·m on joints 1-4, 12 N·m on joints 5-7);
* the Franka Hand is driven through the upstream ``split`` tendon by a stiff position servo whose
  ``forcerange`` (the squeeze force, set per grasp by GripLab) is capped at the hand's 70 N continuous force;
* a ``grasp_site`` centred between the two fingertip pads (z = 0.0584 + 0.0445 m in the hand frame), turned
  180 deg about z so that its y axis matches the finger closing axis convention GripLab uses for the YAM.
"""
from __future__ import annotations

import argparse
import math
import pathlib
import re
import shutil
import struct

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "assets" / "panda"

KP = {1: 4500, 2: 4500, 3: 3500, 4: 3500, 5: 2000, 6: 2000, 7: 2000}   # upstream gainprm / biasprm
KV = {1: 450, 2: 450, 3: 350, 4: 350, 5: 200, 6: 200, 7: 200}
TAU = {1: 87, 2: 87, 3: 87, 4: 87, 5: 12, 6: 12, 7: 12}                # Franka joint torque limits [N·m]
GRIP_MAX = 70                                                          # Franka Hand continuous force [N]
GRIP_KP = 8000.0


NOTICE = """# Franka Emika Panda model

`panda_griplab.xml` and `assets/*.stl` are derived from the Franka Emika Panda MJCF in DeepMind's
MuJoCo Menagerie (`google-deepmind/mujoco_menagerie`, directory `franka_emika_panda/`), licensed under the
Apache License 2.0 (see `LICENSE`). Menagerie derived the model from Franka Emika's public `franka_description`.

`scripts/make_panda_griplab.py` builds this folder from an upstream checkout:

* the upstream visual OBJ submeshes are re-encoded as binary STL (same triangles); `hand.stl` is the upstream
  hand collision mesh. `panda.png` and the arm collision meshes are not shipped;
* gripper-only collisions, gravity compensation, position servos with the upstream PD gains and the Panda's
  joint torque limits, a force-limited Franka Hand servo on the upstream finger tendon (70 N cap), and a
  `grasp_site` between the fingertip pads.

The kinematic tree, inertials, joint ranges, materials, fingertip pads, finger tendon and equality are unchanged.
"""


def obj_to_stl(src: pathlib.Path, dst: pathlib.Path) -> int:
    verts, tris = [], []
    for line in src.read_text().splitlines():
        if line.startswith("v "):
            verts.append(tuple(float(x) for x in line.split()[1:4]))
        elif line.startswith("f "):
            idx = [int(tok.split("/")[0]) for tok in line.split()[1:]]
            idx = [i - 1 if i > 0 else len(verts) + i for i in idx]
            for k in range(1, len(idx) - 1):           # fan-triangulate polygons
                tris.append((idx[0], idx[k], idx[k + 1]))
    buf = bytearray(b"GripLab binary STL from MuJoCo Menagerie franka_emika_panda".ljust(80, b" "))
    buf += struct.pack("<I", len(tris))
    for a, b, c in tris:
        A, B, C = verts[a], verts[b], verts[c]
        u = [B[i] - A[i] for i in range(3)]
        v = [C[i] - A[i] for i in range(3)]
        n = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]]
        ln = math.sqrt(sum(x * x for x in n)) or 1.0
        buf += struct.pack("<12fH", *(x / ln for x in n), *A, *B, *C, 0)
    dst.write_bytes(bytes(buf))
    return len(tris)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="path to mujoco_menagerie/franka_emika_panda")
    args = ap.parse_args()
    src = pathlib.Path(args.src)
    xml = (src / "panda.xml").read_text()

    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "assets").mkdir(parents=True)
    for f in ("LICENSE",):
        shutil.copy(src / f, OUT / f)

    # 1. meshes: visual OBJ -> binary STL; keep only the collision meshes GripLab uses (hand)
    ntri = 0
    for name in re.findall(r'<mesh file="([^"]+)\.obj"/>', xml):
        ntri += obj_to_stl(src / "assets" / f"{name}.obj", OUT / "assets" / f"{name}.stl")
        xml = xml.replace(f'<mesh file="{name}.obj"/>', f'<mesh name="{name}" file="{name}.stl"/>')
    shutil.copy(src / "assets" / "hand.stl", OUT / "assets" / "hand.stl")
    xml = re.sub(r'\s*<mesh name="(?:link\d_c\d?|link5_c\d)" file="[^"]+"/>', "", xml)
    xml = re.sub(r'\s*<geom mesh="link\d_c\d?" class="collision"/>', "", xml)
    xml = xml.replace("<!-- Collision meshes -->", "<!-- Collision mesh (hand); fingers collide with finger_0 + fingertip pads -->")

    # 2. gravity compensation on every body
    xml = re.sub(r'<body name="([^"]+)"', r'<body name="\1" gravcomp="1"', xml)

    # 3. grasp site between the fingertip pads (pad centres at z = 0.0584 + 0.0445 in the hand frame)
    xml = xml.replace('<geom mesh="hand_c" class="collision"/>',
                      '<geom mesh="hand_c" class="collision"/>\n'
                      '                      <site name="grasp_site" pos="0 0 0.1029" quat="0 0 0 1" size="0.004" rgba="1 0 0 1" group="5"/>')

    # 4. actuators: position servos (upstream gains + Franka torque limits) and a force-limited hand servo
    acts = [f'    <position name="a_joint{j}" joint="joint{j}" kp="{KP[j]}" kv="{KV[j]}" forcerange="-{TAU[j]} {TAU[j]}"/>'
            for j in range(1, 8)]
    acts.append(f'    <position name="a_gripper" tendon="split" kp="{GRIP_KP:g}" kv="{2 * math.sqrt(GRIP_KP * 0.2):.1f}" '
                f'forcerange="-{GRIP_MAX} {GRIP_MAX}" ctrlrange="-0.005 0.04"/>')
    xml = re.sub(r"<actuator>.*?</actuator>", "<actuator>\n" + "\n".join(acts) + "\n  </actuator>", xml, flags=re.S)
    xml = re.sub(r"\s*<keyframe>.*?</keyframe>", "", xml, flags=re.S)     # GripLab's scene adds its own home key
    xml = xml.replace('<general dyntype="none" biastype="affine" ctrlrange="-2.8973 2.8973" forcerange="-87 87"/>', "")
    xml = xml.replace('<mujoco model="panda">',
                      "<!-- Derived from MuJoCo Menagerie franka_emika_panda/panda.xml (Apache-2.0) "
                      "by scripts/make_panda_griplab.py -->\n<mujoco model=\"panda_griplab\">")
    (OUT / "panda_griplab.xml").write_text(xml)
    (OUT / "NOTICE.md").write_text(NOTICE)
    print(f"wrote {OUT / 'panda_griplab.xml'} and {len(list((OUT / 'assets').glob('*.stl')))} meshes ({ntri:,} visual triangles)")


if __name__ == "__main__":
    main()
