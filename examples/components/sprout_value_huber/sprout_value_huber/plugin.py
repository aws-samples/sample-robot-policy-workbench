"""Huber value loss for fauna-lab's HIM PPO (a level-3 plugin: a new algorithm class, named from the candidate's config)."""
from __future__ import annotations


def register(api, params):
    import torch

    base_name = str(params.get("base", "HIMPPO"))
    if base_name not in api.ppos:
        raise ValueError(f"base {base_name!r}: not one of {sorted(api.ppos)}")
    base = api.ppos[base_name]

    delta = float(params.get("delta", 1.0))

    class Plugin(base):
        """HIMPPO with the clipped value loss's squared error replaced by a Huber loss of threshold ``delta``."""

        def _get_value_loss(self, value_batch, target_values_batch, returns_batch):
            huber = torch.nn.functional.huber_loss
            if self.use_clipped_value_loss:
                clipped = target_values_batch + (value_batch - target_values_batch).clamp(-self.clip_param, self.clip_param)
                return torch.max(huber(value_batch, returns_batch, reduction="none", delta=delta),
                                 huber(clipped, returns_batch, reduction="none", delta=delta)).mean()
            return huber(value_batch, returns_batch, delta=delta)

    Plugin.__name__ = Plugin.__qualname__ = base_name + "Huber"
    api.register_ppo(Plugin.__name__, Plugin)
