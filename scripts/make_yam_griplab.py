#!/usr/bin/env python3
"""Derive assets/yam/yam_griplab.xml from the upstream I2RT YAM MJCF (assets/yam/yam.xml).

Changes (all numbers from mjlab's yam_constants.py):
* position actuators on joint1..6 (PD from effective inertia, DM4340/DM4310 effort limits) + gripper slide;
* armature (reflected rotor inertia) per joint, gravity compensation on arm links;
* gripper-only collisions (link6 + finger geoms), everything else contype/conaffinity 0.
The upstream meshes and kinematic tree are untouched.
"""
import math, pathlib, re
ROOT = pathlib.Path(__file__).resolve().parent.parent / "assets" / "yam"
src = (ROOT / "yam.xml").read_text()

EFF = {"joint1": 0.123153, "joint2": 0.277411, "joint3": 0.232763, "joint4": 0.030154, "joint5": 0.009126, "joint6": 0.002868}
ARM = {"joint1": (0.032, 28.0), "joint2": (0.032, 28.0), "joint3": (0.032, 28.0),
       "joint4": (0.0018, 10.0), "joint5": (0.0018, 10.0), "joint6": (0.0018, 10.0)}
W = 2 * math.pi * 5.0          # 5 Hz closed-loop bandwidth (crisper than mjlab's 2 Hz training default)
ratio = 0.071 / 2.7            # crank gripper transmission [m/rad]
grip_arm = 0.0018 / ratio**2   # reflected armature on the linear finger joint
grip_kp = 5000.0               # stiff position servo; squeeze force is capped by forcerange (= grip force)

xml = src
# 1. gripper-only collisions
xml = xml.replace('<geom group="3" type="capsule"/>', '<geom group="3" type="capsule" contype="0" conaffinity="0"/>')
xml = re.sub(r'(<geom name="(?:link6|lf|rf)_[^"]*_collision")', r'\1 contype="1" conaffinity="1"', xml)
xml = xml.replace('<geom size="0.0006 0 0" type="sphere" rgba="1 0 0 1" group="4"/>',
                  '<geom size="0.0006 0 0" type="sphere" rgba="1 0 0 1" group="4" condim="4"/>')
# camera housing box: no contacts
xml = xml.replace('<geom class="collision" type="box" size=".018 .018 .01" pos="0 0 -0.01" group="4"/>',
                  '<geom class="collision" type="box" size=".018 .018 .01" pos="0 0 -0.01" group="4" contype="0" conaffinity="0"/>')
# 2. gravity compensation on every arm body
xml = re.sub(r'<body name="([^"]+)"', r'<body name="\1" gravcomp="1"', xml)
# 3. drop the upstream spotlight / camera (GripLab renders with three.js)
xml = re.sub(r'\s*<light name="spotlight"[^>]*/>', '', xml)
xml = re.sub(r'\s*<camera name="front_cam"[^>]*/>', '', xml)
# 4. armature + joint damping
for j, (arm, _) in ARM.items():
    xml = xml.replace(f'<joint name="{j}"', f'<joint name="{j}" armature="{arm}" damping="0.1"')
xml = xml.replace('<joint class="finger" name="left_finger"', f'<joint class="finger" name="left_finger" armature="{grip_arm:.4f}" damping="2"')
xml = xml.replace('<joint class="finger" name="right_finger"', '<joint class="finger" name="right_finger" damping="2"')
# 5. actuators
acts = []
for j, (arm, eff) in ARM.items():
    kp = EFF[j] * W * W
    kv = 2.0 * EFF[j] * W
    acts.append(f'    <position name="a_{j}" joint="{j}" kp="{kp:.4f}" kv="{kv:.4f}" forcerange="-{eff} {eff}" ctrlrange="-3.2 3.7"/>')
acts.append(f'    <position name="a_gripper" joint="left_finger" kp="{grip_kp}" kv="{2*math.sqrt(grip_kp*grip_arm):.2f}" forcerange="-38 38" ctrlrange="-0.003 0.038"/>')
xml = xml.replace("</equality>", "</equality>\n\n  <actuator>\n" + "\n".join(acts) + "\n  </actuator>")
xml = xml.replace('<mujoco model="yam_v0">', '<!-- Derived from the I2RT YAM MJCF (mjlab asset zoo, Apache-2.0) by scripts/make_yam_griplab.py -->\n<mujoco model="yam_griplab">')
(ROOT / "yam_griplab.xml").write_text(xml)
print("wrote", ROOT / "yam_griplab.xml")
