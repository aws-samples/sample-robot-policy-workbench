# robots-sim: Sprout walking policies (`engine: fauna`)

Read this file only when `experiment.yaml` says `engine: fauna` (robot `sprout`, Fauna Robotics' humanoid). It replaces
the simulator files: there is no run, scene or control stack here.

The rules, the `rs` commands and the exit codes in `SKILL.md` apply here too.

- **What a candidate is.** `src/candidate.yaml` holds a `training:` block (a reinforcement-learning recipe of fauna-lab:
  `fauna_sprout_walk` trains with HIM PPO, `fauna_sprout_compliant_walk` with FIM PPO), or `model:` naming a model that was
  already trained and evaluated. `evaluate.sh` (`rs experiment run`) trains the block (cached by its content: the same block
  never trains twice), reads the evaluation the training job ran on its exported policy, reads the baseline model's
  evaluation, and compares them episode by episode.
- **The score.** `tracking_score`: the share of the 1000 control steps of an episode (20 s at 50 Hz) in which the base's
  velocity is within 0.25 m/s of the commanded velocity and its yaw rate within 0.35 rad/s, zero after a fall, averaged over the
  evaluation episodes. The commands (they change every 5 s) and two pushes per episode are drawn from a seed, the same for
  every policy. It is computed on the **exported ONNX policy** through the robot's runtime contract, in a process that the
  candidate cannot touch. `metrics.json` also has `fall_rate`, `rms_lin`, `rms_ang`, `peak_current_a` and `paired` (an exact
  sign test of the episodes against the baseline's: use its `p`, not the overlap of two intervals).
- **What you may change** (the platform checks every path and value; a wrong one is refused with the reason):
  - `training.overrides`: paths of the environment config, relative to it, for example
    `rewards.foot_clearance.weight`, `rewards.feet_slide.weight`, `events.push_robot.params.velocity_range.x` (a `[low, high]`
    pair), `events.push_robot.interval_range_s`, `commands.base_velocity.ranges.lin_vel_x`,
    `curriculum.command_magnitude.params.final_step`. Every reward term of the task has a `weight`.
  - `training.agent`: paths of the runner config, for example `algorithm.learning_rate`, `algorithm.entropy_coef`,
    `algorithm.gamma`, `algorithm.lam`, `algorithm.clip_param`, `algorithm.desired_kl`, `algorithm.num_learning_epochs`,
    `algorithm.symmetry` (true/false), `algorithm.symmetry_beta`, `algorithm.optimizer` (`adam` | `adamw`),
    `num_steps_per_env`, `actor_critic.actor.mlp_hidden_dims` (a list of 2 to 5 sizes), `actor_critic.critic.mlp_hidden_dims`,
    `actor_critic.estimator.n_latents`, `actor_critic.init_noise_std`.
  - `training.iterations`, `numEnvs`, `seed`: only up to the project's `limits` (in `experiment.yaml`): a block over them is
    refused before anything starts.
  - What is not offered is not offered on purpose: the evaluation, its commands, the terminations and the robot.
- **A plugin (code of your own in the trainer).** When the settings above are not enough, a candidate can add Python to
  fauna-lab's trainer: a new algorithm, a new value function or actor-critic, a patch of the environment config (reward,
  observation, event and curriculum terms), a training hook. Put a folder in the project with a `component.yaml`
  (`kind: recipe`, `engine: fauna_lab`, `register: <package>.plugin:register`, `params:`) and a package with
  `register(api, params)`, and name it in the block:

  ```yaml
  training:
    recipe: fauna_sprout_walk
    component: components/sprout_ppo_kl        # a folder of the project
    componentParams: {beta: 0.5}
    agent: {algorithm.class_name: HIMPPOKL}    # the name the plugin registered
  ```

  `api` offers `register_ppo(name, cls)`, `register_actor_critic(name, cls)`, `set_exporter(cls)` (the `PolicyWrapper`
  that exports an actor of a new structure), `set_training_hook(factory)`, `set_symmetry_manager(cls)` and `patch_env_cfg(fn)`; the name is then given to the training through
  `agent: {algorithm.class_name: ...}` or `agent: {actor_critic.class_name: ...}`. A plugin that registers a name that exists
  already is refused. Examples are in the repository's `examples/components/`: `sprout_value_huber`, `sprout_ppo_kl`, `sprout_value_norm`,
  `sprout_critic_layernorm`, `sprout_actor_layernorm` (an actor of a new structure with its exporter), `sprout_single_step_engine`
  and `sprout_staged_seeds`. The first plugin run of a project goes through the 200-iteration smoke stage before
  the full training, so a plugin that does not load costs a few dollars, not an hour.
  - What a plugin cannot change: the exported actor must pass the deploy-bundle checks (it reads only the observations the
    robot computes), and the evaluation runs on the exported graph in another process. A plugin that changes the observation
    the actor needs makes a bundle that fails the check: the training job fails with the reason, and the candidate is invalid.
  - **A replacement rollout loop** (`api.set_rollout_engine(factory)`, level 4): an engine collects the rollout, computes returns and
    updates, in place of the stock loop; `runner.alg` (the actor-critic and its optimizer) stays, so the exported actor is the same
    structure. The engine must also fill the runner's reward buffers (`rewbuffer`, `lenbuffer`, `cur_reward_sum`, `cur_episode_length`),
    or the job logs no mean reward and the platform's smoke gate refuses it. `examples/components/sprout_single_step_engine` is a toy that
    shows the interface.
  - **A whole trainer** (a `train: pkg.mod:fn` entry in `component.yaml`, level 5): `train(ctx, params)` replaces the single training
    session. `ctx.launcher(**changes)` builds fauna-lab's own launcher for the config with `changes` merged into `training`
    (`num_iterations`, `seed`, `resume_train_params`...), `launcher.launch_training_session()` trains it, `ctx.done(launcher)` ends it
    (one environment at a time), `ctx.newest_checkpoint()` finds the latest checkpoint, and `ctx.choose(path)` names the one to export
    (otherwise the newest). Multi-stage training, seed populations with selection and distillation are written this way;
    `examples/components/sprout_staged_seeds` is a two-stage example. Without `register`, the actor and critic classes are fauna-lab's.
  - A plugin changes what is trained, so the same compute rule applies: `limits` (iterations, environments, wall-clock) are
    those of the project, and the platform cuts the training at the wall-clock.
- **Continuing a policy.** `training.initFrom: <model>` starts from the checkpoint (weights, optimizer and curriculum) of a model that
  a Sprout training of the same recipe family produced, or of Fauna's example policy of that family, and trains `iterations` **more**.
  `training.resumeFrom: <training id>` continues a finished training and `iterations` is then the **total**. Use one of them, not both.
  A continued policy does not start from nothing, so the `limits` of the experiment (iterations and wall-clock) count only the new part:
  say in the candidate's notes which model it continues, because the baseline did not have that head start.
- **A clip of the walk.** `training.video: true` records one clip of the trained policy walking (fauna-lab's own recorder, after the
  evaluation; a training with a plugin gets one too). It is off by default and costs a few minutes of GPU. Without it, a person can press
  **Record Demo** on the training's page afterwards. The score does not depend on the clip.
- **Cost and time (measured).** A training runs on one `ml.g7e.2xlarge` ($7.31 per hour) at about 5.1 s per iteration with
  4096 environments (about 710 iterations per hour), plus about 10 minutes of start-up, export and evaluation. The platform
  tells you the estimate when it accepts the job. A 200-iteration run reached a mean reward of 2.05 from -15.2: the
  shipped policies trained for 20000 iterations, so a short training is a different question from "a good walk".
- **Read the evaluation before you change anything.** The first experiment is the baseline's own configuration with another
  seed: its difference to the baseline is the noise of the whole procedure (training and evaluation), and no later gain
  smaller than that is a result.
- **Never** treat a valid bundle or a high score in simulation as safe for the robot. Nothing here deploys anything.
