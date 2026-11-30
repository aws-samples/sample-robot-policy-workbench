"""Every folder the training service registers a model from must be readable by the fleet's task role (the init container
fetches firmware models from there). The Isaac Lab reference model (`<model>_isaaclab`, reference_bundle/) was registered
but not readable (the fleet run fails with 403)."""
from __future__ import annotations

import fnmatch
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
import sys  # noqa: E402
sys.path.insert(0, str(ROOT / "contracts"))


def test_fleet_reads_every_registered_model_folder():
    api = (ROOT / "api/robots_sim_api/trainings.py").read_text()
    folders = {f for f in ("published", "reference_bundle") if f'/{f}/"' in api}
    assert folders == {"published", "reference_bundle"}, folders
    fleet = (ROOT / "infrastructure/cdk/stacks/fleet_stack.py").read_text()
    for f in folders:
        assert f'grant_read(task_role, "training/*/{f}/*")' in fleet, f"fleet task role cannot read training/*/{f}/"


def test_control_role_may_write_every_file_the_supervisor_uploads():
    """The control stack uploads its own recordings; the role allows named files only. nav2.log was added to the
    upload list but not to the role (AccessDenied in the episode's recordingErrors)."""
    sup = (ROOT / "images/control/robots_sim_control/supervisor.py").read_text()
    block = sup[sup.index('files = {"video"'):sup.index("bag_dir = d / \"bag\"")]
    names = set(re.findall(r'd / "([^"]+)"', block)) | {"x.mcap"}
    fleet = (ROOT / "infrastructure/cdk/stacks/fleet_stack.py").read_text()
    allowed = re.findall(r'"runs/\*/ep-\*/([^"]+)"', fleet)
    for n in names:
        assert any(fnmatch.fnmatch(n, a) for a in allowed), f"control role cannot upload {n} (allowed: {allowed})"


def test_replay_file_is_readable_by_runner_and_control_stack():
    from robots_sim_contracts.replay import replay_key

    key = replay_key("20261121-064154-f4c162")
    fleet = (ROOT / "infrastructure/cdk/stacks/fleet_stack.py").read_text()
    for role in ("task_role", "control_role"):
        pats = re.findall(rf'grant_read\({role}, "([^"]+)"\)', fleet)
        assert any(fnmatch.fnmatch(key, p) for p in pats), f"{role} cannot read {key}"


def test_watcher_may_start_runs():
    """The watcher relaunches runs ECS could not place and starts training jobs' evaluation runs."""
    fleet = (ROOT / "infrastructure/cdk/stacks/fleet_stack.py").read_text()
    block = fleet[fleet.index('"WatcherTasksPolicy"'):fleet.index("watcher = lambda_.Function.from_function_attributes")]
    assert '"ecs:RunTask"' in block and '"iam:PassRole"' in block
    platform = (ROOT / "infrastructure/cdk/stacks/platform_stack.py").read_text()
    assert 'grant_put(self.watcher_fn, "runs/*")' in platform
