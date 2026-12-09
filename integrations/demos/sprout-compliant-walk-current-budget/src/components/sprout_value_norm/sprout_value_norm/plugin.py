"""Value-loss normalisation for fauna-lab's HIM PPO (a level-3 plugin: a new algorithm class, named from the candidate's config)."""
from __future__ import annotations


def register(api, params):
    import torch

    base_name = str(params.get("base", "HIMPPO"))
    if base_name not in api.ppos:
        raise ValueError(f"base {base_name!r}: not one of {sorted(api.ppos)}")
    base = api.ppos[base_name]

    momentum = float(params.get("momentum", 0.01))
    if not 0 < momentum <= 1:
        raise ValueError("momentum must be in (0, 1]")

    class Plugin(base):
        """HIMPPO with the value loss on ``(x - mean) / std`` of the returns' running statistics."""

        _ret_mean = None
        _ret_var = None

        def _update_stats(self, returns):
            m, v = returns.detach().mean(), returns.detach().var(unbiased=False)
            if self._ret_mean is None:
                self._ret_mean, self._ret_var = m, v
            else:
                self._ret_mean = (1 - momentum) * self._ret_mean + momentum * m
                self._ret_var = (1 - momentum) * self._ret_var + momentum * v

        def _get_value_loss(self, value_batch, target_values_batch, returns_batch):
            self._update_stats(returns_batch)
            std = torch.sqrt(self._ret_var + 1e-8)
            norm = lambda x: (x - self._ret_mean) / std                       # noqa: E731
            return super()._get_value_loss(norm(value_batch), norm(target_values_batch), norm(returns_batch))

    Plugin.__name__ = Plugin.__qualname__ = base_name + "ValueNorm"
    api.register_ppo(Plugin.__name__, Plugin)
