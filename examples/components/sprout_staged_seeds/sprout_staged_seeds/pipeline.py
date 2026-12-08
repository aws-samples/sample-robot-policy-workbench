"""A two-stage training around fauna-lab's launcher (a level-5 plugin: ``train(ctx, params)`` replaces the single training session)."""
from __future__ import annotations


def train(ctx, params):
    cfg = ctx.exp_cfg["training"]
    total = int(cfg["num_iterations"])
    first = int(params.get("first", total // 2))
    if not 0 < first < total:
        raise ValueError(f"first must be between 1 and {total - 1}")

    stage1 = ctx.launcher(num_iterations=first)
    stage1.launch_training_session()
    ctx.done(stage1)                                  # one environment at a time

    checkpoint = ctx.newest_checkpoint()
    if checkpoint is None:
        raise RuntimeError("the first stage left no checkpoint")
    resume = dict(cfg.get("resume_train_params") or {})
    resume.update(resume_training=True, resume_path=str(checkpoint), resume_curriculum=True)
    stage2 = ctx.launcher(num_iterations=total - first, seed=int(cfg.get("seed", 42)) + 1, resume_train_params=resume)
    stage2.launch_training_session()
    ctx.done(stage2)

    ctx.choose(ctx.newest_checkpoint())
