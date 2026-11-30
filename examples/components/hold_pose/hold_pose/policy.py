"""The smallest arm policy (kind policy): a strands-robots Policy that holds the start pose. Replace ``act`` with an idea.

    rs local run examples/components/hold_pose          # seconds, MuJoCo on this machine
    rs run so101 --scene so101_table_lift --task lift_cube --component examples/components/hold_pose
"""
from strands_robots import Policy


class HoldPose(Policy):
    hz = 30.0                     # control steps per simulated second

    def act(self, obs, *, instruction):
        return None               # None holds; return joint targets in radians (an array in the robot's joint order)


def make_policy(robot, params, instruction):
    return HoldPose()
