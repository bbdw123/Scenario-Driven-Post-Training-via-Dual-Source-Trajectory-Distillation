# UniAD collection representation

This package owns the UniAD-specific representation of captured data. It is
next to `collection/` because it consumes the immutable episode produced by the
collector and defines the model-native sample contract:

- `sensor_input.py` resolves exact six-camera consumed frames, temporal history,
  calibration and CAN-bus metadata;
- `builder.py` converts shared `posttraining_v1` raw facts to
  `uniad_derived_v1` descriptors;
- `__init__.py` exposes the stable adapter boundary.

It never owns the CARLA writer, raw episode storage, JPEG/NPZ persistence, or
batch results. Those remain in `src/onsite_common/collection` and `data/`.
The training adapter imports this package; workflow shells only call the public
CLI and never encode these paths themselves.
