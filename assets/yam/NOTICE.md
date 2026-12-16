# I2RT YAM model

`yam.xml` and `assets/*.stl` are the I2RT YAM arm MJCF and meshes from the mjlab asset zoo
(`src/mjlab/asset_zoo/robots/i2rt_yam/xmls/`), licensed under the Apache License 2.0 (see `LICENSE`).

`yam_griplab.xml` is derived from `yam.xml` by `scripts/make_yam_griplab.py`: position actuators and
armature from mjlab's `yam_constants.py`, a force-limited gripper servo, gravity compensation and
gripper-only collisions. The kinematic tree and meshes are unchanged.
