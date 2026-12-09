"""fauna-lab's ``scripts/export.py`` with the candidate's plugin and runner overrides (fauna_common.py).

    isaaclab.sh -p fauna_export.py --config <yaml> --load-model <checkpoint> --export-path <dir> --headless [--component-*]

Exports the checkpoint to a deploy bundle exactly as ``export.py`` does; the only difference is that the runner is built with
the same registered classes and overrides the training used, so a checkpoint of a candidate's own algorithm or critic loads.
"""
import argparse
import os
import sys
from pathlib import Path

FAUNA = Path(os.environ.get("FAUNA_LAB_PATH", "/opt/fauna-lab"))
sys.path.insert(0, str(FAUNA / "scripts"))

from _app import launch, load_config, run  # noqa: E402

import fauna_common  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--config", required=True)
parser.add_argument("--load-model", required=True)
parser.add_argument("--export-path", required=True)
fauna_common.add_arguments(parser)
args, simulation_app = launch(parser)

import json  # noqa: E402

import torch  # noqa: E402

from fauna_lab.envs.launchers import InferenceLauncher  # noqa: E402

PLUGIN = fauna_common.load_plugin(args)
_Launcher = fauna_common.launcher_class(InferenceLauncher, json.loads(args.agent_overrides), PLUGIN)


def main() -> None:
    exp_cfg = load_config(args.config)
    exp_cfg.setdefault("exporting", {})["export_path"] = args.export_path
    launcher = _Launcher(exp_cfg, checkpoint_path=args.load_model)
    with torch.inference_mode():
        inputs = launcher.get_measurements()
        outputs = launcher.run_inference(inputs)
    launcher.export_policy(inputs, outputs, default_name=Path(args.config).name)
    launcher.terminate()


if __name__ == "__main__":
    run(main)          # fauna-lab c2457d8: run() ends the process itself (os._exit)
