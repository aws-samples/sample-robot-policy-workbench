"""fauna-lab's ``scripts/train.py`` with the runner/algorithm overrides of a robots-sim request (images/rl, fauna_job.py).

Runs in the fauna-lab checkout (the working directory) under Isaac Lab's Python, like ``scripts/train.py``:

    isaaclab.sh -p fauna_train.py --config <yaml> --headless --max_iterations N --num_envs E --run_name R \\
        --env-overrides '{"rewards.alive.weight": 1.0}' --agent-overrides '{"algorithm.lam": 0.9}'

``--component-dir/--component-register/--component-params`` load a plugin (fauna_plugin.py) before the runner is built.
``--env-overrides`` go to fauna-lab's own ``--override`` mechanism (paths relative to the env cfg). ``--agent-overrides`` are
applied to the runner cfg after fauna-lab has loaded it and before the runner is built (paths relative to the runner cfg);
fauna-lab has no flag for them. Both use fauna-lab's ``apply_overrides``: a path that does not exist, or a value of the
wrong type, stops the job with the path in the message, before any training.
"""
import argparse
import json
import os
import sys
from pathlib import Path

FAUNA = Path(os.environ.get("FAUNA_LAB_PATH", "/opt/fauna-lab"))
sys.path.insert(0, str(FAUNA / "scripts"))

from _app import launch, load_config, run  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--config", required=True)
parser.add_argument("--run_name", default=None)
parser.add_argument("--num_envs", type=int, default=None)
parser.add_argument("--max_iterations", type=int, default=None)
parser.add_argument("--env-overrides", default="{}")
import fauna_common  # noqa: E402

fauna_common.add_arguments(parser)
args, simulation_app = launch(parser)

from fauna_lab.envs.launchers import TrainLauncher  # noqa: E402

PLUGIN = fauna_common.load_plugin(args)
_Launcher = fauna_common.launcher_class(TrainLauncher, json.loads(args.agent_overrides), PLUGIN)
PIPELINE = fauna_common.load_pipeline(args)


def main() -> None:
    exp_cfg = load_config(args.config)
    if args.run_name is not None:
        exp_cfg["training"]["run_name"] = args.run_name
    if args.num_envs is not None:
        exp_cfg["training"]["num_envs"] = args.num_envs
    if args.max_iterations is not None:
        exp_cfg["training"]["num_iterations"] = args.max_iterations
    env = json.loads(args.env_overrides)
    if env:
        print(f"[fauna_train] env overrides: {json.dumps(env, sort_keys=True)}", flush=True)
    if PIPELINE is not None:
        # level 5: the plugin's own pipeline around fauna-lab's launcher (stages, seeds, selection); it leaves checkpoints in the log
        # directory and may name one with ctx.choose(); an environment is built per launcher, so each is terminated when done
        import fauna_plugin

        launched = []

        def make(cfg):
            launched.append(_Launcher(cfg, env_cfg_overrides=env or None))
            return launched[-1]
        log_dir = FAUNA / exp_cfg["experiment"]["log_path"]
        ctx = fauna_plugin.Pipeline(exp_cfg, make, log_dir, PLUGIN)
        try:
            PIPELINE(ctx, json.loads(args.component_params))
        finally:
            for t in launched:
                ctx.done(t)
        return
    trainer = _Launcher(exp_cfg, env_cfg_overrides=env or None)
    trainer.launch_training_session()
    trainer.terminate()


if __name__ == "__main__":
    run(main)          # fauna-lab c2457d8: run() ends the process itself (os._exit)
