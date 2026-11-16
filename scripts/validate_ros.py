#!/usr/bin/env python3
"""Measure the running default simulation without changing its target."""
import argparse
import asyncio
import json
import os
from pathlib import Path
import time
import urllib.request

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState
from common_msgs.msg import HardwareStates, JointTrajectoryWrapper, MeshcatVis
from scipy.spatial.transform import Rotation
import websockets
import yaml


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seconds', type=int, default=60)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    rclpy.init()
    node = Node('release_validation')
    counts = dict.fromkeys(['state', 'command', 'trajectory', 'meshcat'], 0)
    latest = {}
    errors = []
    config = Path(os.environ['INHAND_SOURCE']) / 'high_level/models/config/allegro_3d_sphere.yaml'
    target = np.asarray(yaml.safe_load(config.read_text())['target_xu_so3'])
    desired = Rotation.from_quat(target[[1, 2, 3, 0]])

    def callback(key):
        def receive(message):
            if key == 'state':
                values = [*message.q.data, *message.v.data, *message.w_meas.data]
                q = message.obj_pose.orientation
                values.extend([q.x, q.y, q.z, q.w])
                if not np.isfinite(values).all():
                    raise RuntimeError('Nonfinite hardware state')
                if np.linalg.norm([q.x, q.y, q.z, q.w]) < 1e-6:
                    raise RuntimeError('Invalid object quaternion')
                actual = Rotation.from_quat([q.x, q.y, q.z, q.w])
                errors.append(float(np.degrees((desired.inv() * actual).magnitude())))
            elif key == 'command':
                if not message.position or not np.isfinite(message.position).all():
                    raise RuntimeError('Invalid joint command')
            elif key == 'trajectory':
                if not message.traj.points or not all(np.isfinite(p.positions).all()
                                                     for p in message.traj.points):
                    raise RuntimeError('Invalid high-level trajectory')
            counts[key] += 1
            latest[key] = time.monotonic()
        return receive

    subscriptions = [node.create_subscription(kind, topic, callback(key), qos_profile_sensor_data)
        for kind, topic, key in [
            (HardwareStates, '/hardware_states', 'state'),
            (JointState, '/mujoco_ros/joint_commands', 'command'),
            (JointTrajectoryWrapper, '/high_level_traj', 'trajectory'),
            (MeshcatVis, '/meshcat/visualization', 'meshcat')]]
    try:
        deadline = time.monotonic() + 90
        while not all(counts.values()):
            rclpy.spin_once(node, timeout_sec=0.1)
            if time.monotonic() > deadline:
                raise RuntimeError('ROS startup timeout: ' + str(counts))
        port = int(os.environ['MESHCAT_PORT'])
        # Local visualization must bypass any HTTP proxy inherited during setup.
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open('http://127.0.0.1:{}/'.format(port), timeout=10) as response:
            if response.status != 200 or b'meshcat' not in response.read().lower():
                raise RuntimeError('MeshCat HTTP response is invalid')
        async def receive_scene():
            async with websockets.connect('ws://127.0.0.1:{}/'.format(port),
                                          close_timeout=2, max_size=32 * 1024 * 1024) as connection:
                message = await asyncio.wait_for(connection.recv(), timeout=10)
                if not message:
                    raise RuntimeError('MeshCat WebSocket returned no scene data')
                return len(message)
        websocket_bytes = asyncio.run(asyncio.wait_for(receive_scene(), timeout=20))
        counts.update(dict.fromkeys(counts, 0))
        errors.clear()
        started = time.monotonic()
        while time.monotonic() - started < args.seconds:
            rclpy.spin_once(node, timeout_sec=0.1)
            if any(time.monotonic() - timestamp > 10 for timestamp in latest.values()):
                raise RuntimeError('A ROS stream stopped publishing')
        elapsed = time.monotonic() - started
        if not all(count >= 5 for count in counts.values()) or not errors:
            raise RuntimeError('Insufficient ROS messages: ' + str(counts))
        result = {'scope': 'functional check; convergence is reported separately',
            'target_wxyz': target.tolist(), 'duration_seconds': elapsed,
            'messages': counts, 'rates_hz': {key: count / elapsed for key, count in counts.items()},
            'initial_error_deg': errors[0], 'final_error_deg': errors[-1],
            'minimum_error_deg': min(errors), 'reached_5deg': min(errors) < 5,
            'meshcat_http': 200, 'meshcat_websocket_bytes': websocket_bytes}
        args.output.write_text(json.dumps(result, indent=2) + '\n')
        print(json.dumps(result), flush=True)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
