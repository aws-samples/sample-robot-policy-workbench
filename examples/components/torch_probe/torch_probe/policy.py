"""Prints what PyTorch sees (the GPU control host's device), then holds the pose: replace act() with a network."""
import torch
from strands_robots import Policy


class TorchHold(Policy):
    hz = 30.0

    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.net = torch.nn.Linear(6, 6).to(self.device)        # a stand-in for a model

    def act(self, obs, *, instruction=None):
        return None


def make_policy(robot, params, instruction):
    p = TorchHold()
    print(f"[torch_probe] torch {torch.__version__} on {p.device}"
          f"{' (' + torch.cuda.get_device_name(0) + ')' if p.device == 'cuda' else ''}", flush=True)
    return p
