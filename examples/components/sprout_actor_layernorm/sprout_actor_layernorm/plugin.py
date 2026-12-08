"""An actor with LayerNorm and its exporter (a level-3 plugin: a new actor-critic class and a ``PolicyWrapper`` subclass)."""
from __future__ import annotations


def register(api, params):
    from fauna_lab.rl.him.him_actor_critic import HIMActorCritic
    from fauna_lab.rl.inference.him import HIMPolicyWrapper
    from fauna_lab.rl.utils import build_mlp, get_activation

    class HIMActorCriticActorLN(HIMActorCritic):
        """HIMActorCritic whose actor MLP has a LayerNorm after each hidden Linear (the estimator and the critic are unchanged)."""

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            cfg = self.cfg
            self.actor = build_mlp(self.n_actor_obs, cfg.actor.mlp_hidden_dims, get_activation(cfg.actor.activation_fn),
                                   self.num_actions, layer_norm=True)

    class HIMPolicyWrapperActorLN(HIMPolicyWrapper):
        """Exports the actor above. It reads the actor through ``actor_critic.actor`` as the stock wrapper does, so nothing else
        changes; a wrapper is where a differently-shaped actor (other inputs, a recurrent core) says how to export it."""

    api.register_actor_critic("HIMActorCriticActorLN", HIMActorCriticActorLN)
    api.set_exporter(HIMPolicyWrapperActorLN)
