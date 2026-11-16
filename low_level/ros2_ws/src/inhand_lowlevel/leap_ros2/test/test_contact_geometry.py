"""Regression checks for predicted geometry used before tactile contact exists."""
import unittest
from types import SimpleNamespace

import numpy as np
from scipy.linalg import block_diag
from rclpy.serialization import serialize_message, deserialize_message
from common_msgs.msg import ContactGeometry, JointTrajectoryWrapper
from geometry_msgs.msg import Vector3
from trajectory_msgs.msg import JointTrajectoryPoint
from pydrake.geometry import Sphere, Box
from pydrake.math import RigidTransform

from leap_ros2.contact_controller import LeapContactController
from leap_ros2.contact_geometry import ObjectSurface
from leap_ros2.contact_model_grampc import SoftContactV3
from leap_ros2.utils import (
    HardwareState, LowLevelContactPtsSource, LowLevelMPCProblemData,
    convert_ros_traj_to_drake_traj, cross_product_matrix,
)


class ContactGeometryTest(unittest.TestCase):
    def make_reference(self, with_geometry=True):
        message = JointTrajectoryWrapper()
        message.traj.header.stamp.sec = 10
        for k in range(4):
            # Deliberately varying normal magnitudes: unweighted point averaging
            # would break the radial identity after interpolation.
            angle = .5*k
            unit = np.array([[np.cos(angle), np.sin(angle), 0.],
                             [0., np.cos(angle), np.sin(angle)]])
            weights = np.array([.1, .8, .3, .6])[k] * np.array([1., 2.])
            normals = weights[:, None] * unit
            knot = JointTrajectoryPoint()
            knot.positions = [0.]*4
            knot.velocities = [0.]*4
            knot.effort = [1., 0., 0., 1., 0., 0.]
            knot.accelerations = normals.flatten().tolist()
            knot.time_from_start.nanosec = k*100000000
            message.traj.points.append(knot)
            if with_geometry:
                moment = .06*normals
                message.contact_geometry.append(ContactGeometry(
                    weighted_offsets=[Vector3(x=float(v[0]), y=float(v[1]), z=float(v[2])) for v in moment],
                    weights=weights.tolist()))
        # Exercise the actual generated ROS interface, not a Python stand-in.
        message = deserialize_message(serialize_message(message), JointTrajectoryWrapper)
        return convert_ros_traj_to_drake_traj(message.traj, message.contact_geometry)

    def make_controller(self):
        c = LeapContactController.__new__(LeapContactController)
        c.nc, c.nq, c.mpc_horizon, c.time_step = 2, 4, 10, .03
        c.remap_high2pin = np.arange(c.nq)
        c.T_fake2pinworld = np.diag([-1., 1., -1.])
        c.reference_contact_offsets = np.zeros((c.nc, 3))
        c.reference_contact_valid = np.zeros(c.nc, dtype=bool)
        c.object_surface = ObjectSurface([(RigidTransform(), Sphere(.06))])
        c.measured_obj_rotation = c.T_fake2pinworld.copy()
        c.measured_obj_quat = np.array([1., 0., 0., 0.])
        c.measured_obj_pos = np.array([.25, -.4, .7])
        c.measured_obj_contact_pts = np.zeros((c.nc, 3))
        c.measured_force = np.zeros((c.nc, 3))
        c.contact_pts_src = LowLevelContactPtsSource.MEASURED
        c.mpc_data = LowLevelMPCProblemData(c.nc, c.nq, c.time_step, c.mpc_horizon)
        c.force_lower_bound, c.force_upper_bound = .5, 2.
        c.Ke_scalar, c.Qf_scalar, c.Qp_scalar = 200., .1, 200.
        c.Kp = 4.*np.eye(c.nq)
        c.Ke = [np.zeros((3, 3)) for _ in range(c.nc)]
        c.Qf = np.zeros((3*c.nc, 3*c.nc))
        c.Qp_cart_mode = [np.eye(6) for _ in range(c.nc)]
        c.config = SimpleNamespace(debug=False)
        return c

    def test_weighted_sphere_geometry_preserves_normal_stiffness(self):
        ref, c = self.make_reference(), self.make_controller()
        c.calc_reference(10., ref)
        self.assertTrue(np.all(np.linalg.norm(c.reference_contact_offsets, axis=1) < .06-1e-4))
        points, normals = c.get_contact_geometry()
        np.testing.assert_allclose(np.linalg.norm(points-c.measured_obj_pos, axis=1), .06, atol=1e-14)
        for i, n in enumerate(normals):
            nn = np.outer(n, n)
            np.testing.assert_allclose(c.Ke[i]/c.Ke_scalar, nn, atol=1e-14)
            np.testing.assert_allclose(c.Qf[3*i:3*i+3,3*i:3*i+3]/c.Qf_scalar, nn, atol=1e-14)
            np.testing.assert_allclose(c.Qp_cart_mode[i][:3,:3]/c.Qp_scalar+nn, np.eye(3), atol=1e-14)
        G = c.compute_grasping_matrix()[3:]
        J = [np.random.default_rng(i).normal(size=(3, c.nq)) for i in range(c.nc)]
        K = block_diag(*c.compute_stiffness(J))
        np.testing.assert_allclose(G@K, 0., atol=1e-12)
        problem = SimpleNamespace(Gmat=c.compute_grasping_matrix(),
                                  object_unconstrained_dims=np.array([3,4,5]),
                                  enable_coupling=True, K_coup_stored={})
        Kc = SoftContactV3.get_K_coup(problem, 0., K)
        np.testing.assert_allclose(Kc, K, atol=1e-10, rtol=1e-10)
        # Translating the measured center must not change the lever arms.
        c.measured_obj_pos += [1., -2., .5]
        np.testing.assert_allclose(c.compute_grasping_matrix()[3:], G, atol=1e-14)

    def test_measured_contact_takes_precedence(self):
        ref, c = self.make_reference(), self.make_controller()
        c.calc_reference(10., ref)
        actual = np.array([.21, -.36, .72])
        c.measured_obj_contact_pts[0] = actual
        c.calc_reference(10., ref)
        np.testing.assert_allclose(c.get_object_contact_pts()[0], actual, atol=1e-14)
        n = (actual-c.measured_obj_pos)/.06
        np.testing.assert_allclose(c.Ke[0]/c.Ke_scalar, np.outer(n,n), atol=1e-14)
        expected = cross_product_matrix(actual-c.measured_obj_pos)
        np.testing.assert_allclose(c.compute_grasping_matrix()[3:, :3], expected)
        # A real contact at world zero is valid when its measured force is nonzero.
        c.measured_obj_contact_pts[0] = 0.
        c.measured_force[0, 0] = .1
        n = -c.measured_obj_pos/np.linalg.norm(c.measured_obj_pos)
        np.testing.assert_allclose(c.get_contact_geometry()[1][0], n, atol=1e-14)

    def test_missing_geometry_does_not_reuse_previous_offset(self):
        c = self.make_controller()
        c.calc_reference(10., self.make_reference())
        self.assertGreater(np.linalg.norm(c.reference_contact_offsets), 0.)
        c.calc_reference(10., self.make_reference(with_geometry=False))
        np.testing.assert_array_equal(c.compute_grasping_matrix()[3:], np.zeros((3, 6)))

    def test_undefined_sphere_center_does_not_choose_an_arbitrary_normal(self):
        c = self.make_controller()
        c.reference_contact_valid[:] = True
        c.calc_HFMC_matrices(np.ones(c.nc, dtype=bool))
        np.testing.assert_array_equal(c.get_contact_geometry()[1], np.zeros((c.nc,3)))
        np.testing.assert_array_equal(c.Ke, np.zeros((c.nc,3,3)))

    def test_box_projection_and_normal_use_the_measured_object_rotation(self):
        c = self.make_controller()
        c.object_surface = ObjectSurface([(RigidTransform(), Box(.08,.10,.12))])
        state = HardwareState(4, 4, 2)
        state.obj_pos[:] = [.2,-.1,.4]
        # Same in-place assignment as the hardware-state ROS callback; an
        # integer quaternion buffer would silently truncate this to zeros.
        state.obj_quat[:] = [np.sqrt(.5),0.,0.,np.sqrt(.5)]
        c.set_measured_object_pose(state.obj_pos, state.obj_quat)
        R = c.measured_obj_rotation
        c.reference_contact_offsets[:] = R @ np.array([.01,.02,.045])
        c.reference_contact_valid[:] = True
        points, normals = c.get_contact_geometry()
        np.testing.assert_allclose(points-c.measured_obj_pos,
                                   np.tile(R @ np.array([.01,.02,.06]),(c.nc,1)),atol=1e-14)
        np.testing.assert_allclose(normals,np.tile(R @ np.array([0.,0.,1.]),(c.nc,1)),atol=1e-14)
        # A box normal is not radial: do not erase legitimate torque coupling.
        self.assertGreater(np.linalg.norm(np.cross(points[0]-c.measured_obj_pos,normals[0])),.01)


if __name__ == '__main__':
    unittest.main()
