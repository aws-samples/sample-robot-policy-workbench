"""Huber value loss for fauna-lab's HIM PPO (a level-3 plugin: a new algorithm class, named from the candidate's config)."""
from __future__ import annotations


def register(api, params):
    import torch

    from fauna_lab.rl.him.him_ppo import HIMPPO

    delta = float(params.get("delta", 1.0))

    class HIMPPOHuber(HIMPPO):
        """HIMPPO with the clipped value loss's squared error replaced by a Huber loss of threshold ``delta``."""

        def _get_value_loss(self, value_batch, target_values_batch, returns_batch):
            huber = torch.nn.functional.huber_loss
            if self.use_clipped_value_loss:
                clipped = target_values_batch + (value_batch - target_values_batch).clamp(-self.clip_param, self.clip_param)
                return torch.max(huber(value_batch, returns_batch, reduction="none", delta=delta),
                                 huber(clipped, returns_batch, reduction="none", delta=delta)).mean()
            return huber(value_batch, returns_batch, delta=delta)

    api.register_ppo("HIMPPOHuber", HIMPPOHuber)
