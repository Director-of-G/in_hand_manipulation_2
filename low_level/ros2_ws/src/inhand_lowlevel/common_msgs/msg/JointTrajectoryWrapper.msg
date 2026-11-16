# Wrapper of trajectory_msgs/JointTrajectory

# headers
std_msgs/Header header_recv_state
std_msgs/Header header_begin_sol
std_msgs/Header header_finish_sol

# low level ctrl mode
std_msgs/Int32 mode

# trajectory
trajectory_msgs/JointTrajectory traj

# Optional contact geometry, one entry per traj.points knot.
ContactGeometry[] contact_geometry
