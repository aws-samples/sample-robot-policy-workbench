"""PPO with a KL penalty for fauna-lab's HIM PPO (a level-3 plugin: a new algorithm class, named from the candidate's config).

``HIMPPO._train_on_batch`` computes the policy's mean and standard deviation, then calls ``_adapt_learning_rate`` with them and
the batch's old values, and later ``_get_symmetry_loss`` whose two results are added to the loss. The first call is used to
keep the tensors, the second to add ``beta`` times the Gaussian KL (old policy to new policy), which keeps its gradient.
"""
from __future__ import annotations


def register(api, params):
    import torch

    base_name = str(params.get("base", "HIMPPO"))
    if base_name not in api.ppos:
        raise ValueError(f"base {base_name!r}: not one of {sorted(api.ppos)}")
    base = api.ppos[base_name]

    beta = float(params.get("beta", 0.5))
    if beta < 0:
        raise ValueError("beta must not be negative")

    class Plugin(base):
        """HIMPPO with ``beta * KL(old || new)`` added to the policy loss."""

        _kl_inputs = None

        def _adapt_learning_rate(self, sigma, old_sigma, mu, old_mu):
            self._kl_inputs = (sigma, old_sigma, mu, old_mu)
            return super()._adapt_learning_rate(sigma, old_sigma, mu, old_mu)

        def _get_symmetry_loss(self, obs_batch, critic_obs_batch, mu_batch, value_batch):
            policy_loss, value_loss = super()._get_symmetry_loss(obs_batch, critic_obs_batch, mu_batch, value_batch)
            if self._kl_inputs is None:
                return policy_loss, value_loss
            sigma, old_sigma, mu, old_mu = (x.float() for x in self._kl_inputs)
            self._kl_inputs = None
            kl = torch.sum(
                torch.log(sigma / old_sigma + 1e-5)
                + (torch.square(old_sigma) + torch.square(old_mu - mu)) / (2.0 * torch.square(sigma)) - 0.5,
                dim=-1,
            ).mean()
            return policy_loss + beta * kl, value_loss

    Plugin.__name__ = Plugin.__qualname__ = base_name + "KL"
    api.register_ppo(Plugin.__name__, Plugin)
