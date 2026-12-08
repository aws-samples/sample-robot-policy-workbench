"""A critic with LayerNorm for fauna-lab's HIM actor-critic (a level-3 plugin: a new actor-critic class, named from the config)."""
from __future__ import annotations


def register(api, params):
    from fauna_lab.rl.him.him_actor_critic import HIMActorCritic
    from fauna_lab.rl.utils import build_mlp, get_activation

    class HIMActorCriticLN(HIMActorCritic):
        """HIMActorCritic whose critic MLP has a LayerNorm after each hidden Linear."""

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            cfg = self.cfg
            self.critic = build_mlp(self.n_critic_obs, cfg.critic.mlp_hidden_dims, get_activation(cfg.critic.activation_fn),
                                    cfg.num_value_heads, layer_norm=True)

    api.register_actor_critic("HIMActorCriticLN", HIMActorCriticLN)
