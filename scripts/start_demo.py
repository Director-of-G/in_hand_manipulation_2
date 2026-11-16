#!/usr/bin/python3
import rclpy
from rcl_interfaces.srv import SetParameters
from rcl_interfaces.msg import Parameter, ParameterValue, ParameterType
rclpy.init()
node=rclpy.create_node('container_start_demo')
client=node.create_client(SetParameters,'/highlevel_controller_node/set_parameters')
try:
    if not client.wait_for_service(timeout_sec=60): raise RuntimeError('High-level controller not ready')
    req=SetParameters.Request()
    req.parameters=[Parameter(name='start_task',value=ParameterValue(type=ParameterType.PARAMETER_BOOL,bool_value=True))]
    future=client.call_async(req)
    rclpy.spin_until_future_complete(node,future,timeout_sec=15)
    if not future.done() or not all(x.successful for x in future.result().results):
        raise RuntimeError('Could not start high-level task')
    print('Started the configured manipulation task.',flush=True)
finally:
    node.destroy_node()
    rclpy.shutdown()
