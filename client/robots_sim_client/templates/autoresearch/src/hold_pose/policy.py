"""The component under study: a strands-robots Policy. Replace it with the idea to test."""
from strands_robots import Policy


class HoldPose(Policy):
    """Holds the pose the arm started in. ``act`` returns None (a hold) until it has something to say."""

    hz = 30.0

    def act(self, obs, *, instruction):
        return None


def make_policy(robot, params, instruction):
    return HoldPose()
