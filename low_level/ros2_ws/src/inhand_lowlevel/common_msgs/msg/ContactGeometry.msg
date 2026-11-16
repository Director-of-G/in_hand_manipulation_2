# One knot, in the same finger order and at the same time as the hand trajectory.
# Offsets are relative to the planned object body origin, expressed in qsim world
# axes. Weight by the corresponding raw normal magnitude BEFORE interpolation,
# so averaging these moments and the normals preserves their geometric pairing.
geometry_msgs/Vector3[] weighted_offsets
float64[] weights
