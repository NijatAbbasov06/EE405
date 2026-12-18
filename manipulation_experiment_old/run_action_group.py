import time
import rclpy
from rclpy.node import Node
from servo_controller_msgs.msg import ServosPosition
from manipulation.utils.action_group_controller import ActionGroupController

ACTION_GROUP_SAVE_DIR = '/home/ubuntu/software/arm_pc/ActionGroups'

# Specify the action group name to execute
## TODO: Change the action group name to execute your custom action.
ACTION_GROUP_NAME = "team8"

class ActionGroupExecution(Node):
    def __init__(self, name):
        super().__init__(name)
        self.joints_pub = self.create_publisher(ServosPosition, 'servo_controller', 1)
        self.controller = ActionGroupController(
            self.joints_pub, ACTION_GROUP_SAVE_DIR)

    def execute_action_group(self, name):
        self.controller.run_action(name)
        
def main():
    assert ACTION_GROUP_NAME is not None, "Please set the ACTION_GROUP_NAME variable to your action group name."
    rclpy.init()
    node = ActionGroupExecution("action_group_execution")
    time.sleep(2.)
    node.execute_action_group(ACTION_GROUP_NAME)
    

    start_time = time.time()
    while time.time() - start_time < 3.0:  # Adjust duration based on action length
        rclpy.spin_once(node, timeout_sec=0.1)
        
    node.destroy_node()
    rclpy.shutdown()
    
if __name__ == '__main__':
    main()
