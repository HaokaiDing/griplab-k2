# Franka Emika Panda model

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
