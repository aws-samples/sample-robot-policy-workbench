"""Package validation, scaffolding and scene generation (offline: no AWS, no GPU)."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from robots_sim_contracts.packages import PackageError, load_robot
from robots_sim_contracts.validate import expected_robot_io, validate_all

ROOT = Path(__file__).resolve().parents[1]
CONTROLLERS = ROOT / "images" / "control" / "robots_sim_control" / "controllers"


def test_repo_packages_are_valid():
    rep = validate_all(ROOT / "packages", controllers_src=CONTROLLERS)
    assert rep.ok, "\n".join(map(str, rep.errors))
    assert rep.scene_task[("warehouse_demo", "waypoint_nav")] == "ok"
    assert set(rep.robot_stacks["rover"]) == {"component", "fm_agent", "nav2_waypoints"}


@pytest.fixture()
def pkgs(tmp_path):
    dst = tmp_path / "packages"
    shutil.copytree(ROOT / "packages", dst)
    for m in (ROOT / "tests" / "fixtures" / "models").iterdir():          # a locomotion bundle (none ships)
        shutil.copytree(m, dst / "models" / m.name)
    return dst


def _errors(root: Path) -> list[str]:
    return [str(e) for e in validate_all(root, controllers_src=CONTROLLERS).errors]


def _edit(path: Path, old: str, new: str) -> None:
    text = path.read_text()
    assert old in text, old
    path.write_text(text.replace(old, new, 1))


def test_contract_that_does_not_match_the_robot_is_an_error(pkgs):
    _edit(pkgs / "robots/rover/contract.yaml", "/rover/camera/front/image_raw/compressed, type",
          "/rover/camera/rear/image_raw/compressed, type")
    assert any("which the simulator does not serve" in e and "rear" in e for e in _errors(pkgs))


def test_missing_local_usd_is_an_error_and_isaac_paths_are_accepted(pkgs):
    _edit(pkgs / "robots/rover/robot.yaml", "usd: Isaac/Robots/NVIDIA/NovaCarter/nova_carter.usd", "usd: usd/rover.usd")
    assert any("sim.usd 'usd/rover.usd'" in e for e in _errors(pkgs))
    (pkgs / "robots/rover/usd").mkdir()
    (pkgs / "robots/rover/usd/rover.usd").write_text("#usda 1.0\n")
    assert not any("sim.usd" in e for e in _errors(pkgs))


def test_render_dt_must_be_a_multiple_of_physics_dt(pkgs):
    _edit(pkgs / "robots/rover/robot.yaml", "render_dt: 0.05", "render_dt: 0.055")
    assert any("whole multiple" in e for e in _errors(pkgs))


def test_unknown_legged_policy_is_an_error(pkgs):
    _edit(pkgs / "robots/quadruped/robot.yaml", "spec: spot", "spec: my_dog")
    assert any("sim.policy.spec 'my_dog'" in e for e in _errors(pkgs))


def test_location_inside_an_obstacle_is_an_error(pkgs):
    p = pkgs / "scenes/warehouse_demo/scene.yaml"
    doc = json.loads(p.read_text())
    doc["locations"]["loading_bay"] = {"x": -2.0, "y": 0.0, "yaw": 0.0}      # on RackB
    p.write_text(json.dumps(doc))
    errs = _errors(pkgs)
    assert any("locations.loading_bay" in e and "not on a free cell" in e for e in errs)
    assert any("locations.loading_bay" in e and "inside obstacle RackB" in e for e in errs)


def test_scene_without_the_task_spawn_is_reported(pkgs):
    p = pkgs / "scenes/warehouse_demo/scene.yaml"
    doc = json.loads(p.read_text())
    doc["locations"]["home"] = doc["locations"].pop("dock")
    doc["spawns"] = {"home": doc["spawns"].pop("dock")}
    p.write_text(json.dumps(doc))
    rep = validate_all(pkgs, controllers_src=CONTROLLERS)
    assert rep.scene_task[("warehouse_demo", "waypoint_nav")].startswith("spawn 'dock' is not")


def test_entrypoint_outside_the_audited_package_is_an_error(pkgs):
    _edit(pkgs / "controllers/nav2_waypoints/controller.yaml", "entrypoint: robots_sim_control.controllers.nav2_waypoints",
          "entrypoint: my_company.controller")
    assert any("must be robots_sim_control.controllers.<module>" in e for e in _errors(pkgs))


def test_static_audit_runs_on_the_stack_module(tmp_path, pkgs):
    src = tmp_path / "controllers"
    shutil.copytree(CONTROLLERS, src)
    (src / "nav2_waypoints.py").write_text((src / "nav2_waypoints.py").read_text() + "\nimport omni.usd\n")
    errs = [str(e) for e in validate_all(pkgs, controllers_src=src).errors]
    assert any("static audit: simulator API import" in e for e in errs)


def test_expected_robot_io_matches_the_reference_contracts():
    for name in ("rover", "quadruped"):
        r = load_robot(name, ROOT / "packages")
        exp = expected_robot_io(r.doc)
        assert {x["name"] for x in r.provided_topics()} == exp["provides"]
        assert {x["name"] for x in r.services()} == exp["services"]


def test_usd_reference_order(tmp_path):
    r = load_robot("rover", ROOT / "packages")
    assert r.usd_reference("https://assets/6.2") == "https://assets/6.2/Isaac/Robots/NVIDIA/NovaCarter/nova_carter.usd"
    r.doc["sim"]["usd"] = "omniverse://server/robots/x.usd"
    assert r.usd_reference("https://assets") == "omniverse://server/robots/x.usd"
    local = tmp_path / "robots" / "rover"
    shutil.copytree(ROOT / "packages/robots/rover", local)
    (local / "usd").mkdir()
    (local / "usd" / "x.usd").write_text("#usda 1.0\n")
    r2 = load_robot("rover", tmp_path)
    r2.doc["sim"]["usd"] = "usd/x.usd"
    assert r2.usd_reference("https://assets") == str((local / "usd" / "x.usd").resolve())
    r2.doc["sim"]["usd"] = "usd/missing.usd"
    with pytest.raises(PackageError):
        r2.usd_reference(None)


def test_warehouse_generator_reproduces_the_committed_scene(tmp_path):
    dst = tmp_path / "packages" / "scenes" / "warehouse_demo"
    shutil.copytree(ROOT / "packages/scenes/warehouse_demo", dst)
    (tmp_path / "contracts").symlink_to(ROOT / "contracts")
    subprocess.run([sys.executable, str(dst / "generate.py")], check=True, capture_output=True)
    for f in ("scene.usda", "map.pgm", "map.yaml", "scene.yaml"):
        assert (dst / f).read_bytes() == (ROOT / "packages/scenes/warehouse_demo" / f).read_bytes(), f


@pytest.mark.parametrize("kind,name", [("robot-wheeled", "my_amr"), ("robot-legged", "my_dog"), ("scene", "small_hall"),
                                       ("task", "patrol"), ("control-stack", "my_stack")])
def test_scaffolded_packages_validate(tmp_path, kind, name):
    repo = tmp_path / "repo"
    for d in ("contracts", "templates", "scripts", "packages"):
        shutil.copytree(ROOT / d, repo / d)
    shutil.copytree(CONTROLLERS, repo / "images/control/robots_sim_control/controllers")
    out = subprocess.run([sys.executable, str(repo / "scripts/new_package.py"), kind, name], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    if kind == "robot-wheeled":                    # the template points at usd/<name>.usd: the user adds the asset
        (repo / f"packages/robots/{name}/usd").mkdir()
        (repo / f"packages/robots/{name}/usd/{name}.usd").write_text("#usda 1.0\n")
    rep = validate_all(repo / "packages", controllers_src=repo / "images/control/robots_sim_control/controllers")
    assert rep.ok, "\n".join(map(str, rep.errors))
    assert not [f for f in rep.findings if name in f.where], [str(f) for f in rep.findings]
    if kind == "scene":
        assert rep.scene_task[(name, "waypoint_nav")] == "ok"


def test_model_bundle_checks_files_and_pins_the_hash(tmp_path):
    import hashlib
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "images" / "sim"))
    from sim_app.adapters import model_bundle

    m = tmp_path / "models" / "spot_v2"
    m.mkdir(parents=True)
    for f in ("env.yaml", "IO_descriptors.yaml"):
        (m / f).write_text("x")
    with pytest.raises(RuntimeError, match="lacks"):
        model_bundle(tmp_path, "spot_v2")
    (m / "policy.pt").write_bytes(b"model")
    sha = hashlib.sha256(b"model").hexdigest()
    assert model_bundle(tmp_path, "spot_v2") == (m.resolve(), sha)             # no model.yaml: nothing to compare
    (m / "model.yaml").write_text(f"bundle:\n  sha256: {{policy.pt: '{sha}'}}\n")
    assert model_bundle(tmp_path, "spot_v2")[1] == sha
    (m / "model.yaml").write_text("bundle:\n  sha256: {policy.pt: '" + "0" * 64 + "'}\n")
    with pytest.raises(RuntimeError, match="pins"):
        model_bundle(tmp_path, "spot_v2")
    with pytest.raises(RuntimeError, match="outside"):
        model_bundle(tmp_path, "../..")


def test_firmware_model_validation(pkgs):
    """A locomotion bundle is checked against the robot that runs it: the files are those of the bundle, the training
    physics step is the robot's, and the robot lists the policy type."""
    assert _errors(pkgs) == []
    m = pkgs / "models" / "spot_fixture"
    original = (m / "policy.pt").read_bytes()
    (m / "policy.pt").write_bytes(b"tampered")
    assert any("SHA-256" in e or "bundle.sha256" in e for e in _errors(pkgs))
    (m / "policy.pt").write_bytes(original)
    robot = pkgs / "robots" / "quadruped" / "robot.yaml"
    text = robot.read_text()
    _edit(robot, "physics_dt: 0.002", "physics_dt: 0.005")
    assert any("wrong rate" in e for e in _errors(pkgs))
    robot.write_text(text)
    _edit(robot, "    models: {policy_types: [isaaclab_locomotion]}\n", "")
    assert any("does not list isaaclab_locomotion" in e for e in _errors(pkgs))
    robot.write_text(text)
    (m / "IO_descriptors.yaml").unlink()
    assert any("IO_descriptors.yaml is missing" in e for e in _errors(pkgs))


def test_make_policy_bundle_normalises_isaaclab3_env(tmp_path):
    """Isaac Lab 3.0 exports schema configs with ``func`` and articulation_props as a per-backend list; the Isaac Sim
    6.2 policy runner sets every key as a USD attribute (seen on the fleet: 'physxRigidBody:func'). Other python tags
    (tuples, slices) must survive the rewrite."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import make_policy_bundle as mpb
    import yaml

    run = tmp_path / "run"
    for d in ("exported", "params", "io_descriptors"):
        (run / d).mkdir(parents=True)
    (run / "exported" / "policy.pt").write_bytes(b"m")
    (run / "io_descriptors" / "IO_descriptors.yaml").write_text("actions: []\n")
    (run / "params" / "env.yaml").write_text(
        "sim:\n  gravity: !!python/tuple\n  - 0.0\n  - -9.81\n"
        "scene:\n  robot:\n    spawn:\n"
        "      rigid_props:\n        func: isaaclab.sim.schemas:apply_namespaced\n        linear_damping: 0.0\n"
        "        _usd_namespace: physxRigidBody\n"
        "      articulation_props:\n"
        "      - func: isaaclab.sim.schemas:apply_namespaced\n        enabled_self_collisions: true\n"
        "        _usd_namespace: physxArticulation\n"
        "      - func: isaaclab.sim.schemas:apply_namespaced\n        self_collision_enabled: true\n"
        "        _usd_namespace: newton\n"
        "events:\n  push:\n    joint_ids: !!python/object/apply:builtins.slice\n    - null\n    - null\n    - null\n")
    meta = mpb.make_bundle(run, tmp_path / "out")
    assert set(meta["files"]) == {"policy.pt", "env.yaml", "IO_descriptors.yaml"}
    text = (tmp_path / "out" / "env.yaml").read_text()
    assert "!!python/tuple" in text and "!!python/object/apply:builtins.slice" in text and "func:" not in text
    env = yaml.load(text, Loader=mpb._Loader)  # noqa: S506
    spawn = env["scene"]["robot"]["spawn"]
    assert spawn["articulation_props"] == {"enabled_self_collisions": True, "_usd_namespace": "physxArticulation"}
    assert spawn["rigid_props"] == {"linear_damping": 0.0, "_usd_namespace": "physxRigidBody"}
    assert len(meta["env_changes"]) == 3


def test_motor_units_derived_from_registry(tmp_path):
    pytest.importorskip("strands_robots")
    src = Path(__file__).resolve().parents[1] / "packages" / "robots" / "so101"
    stated = load_robot("so101").doc["base"]["motor_units"]
    dst = tmp_path / "robots" / "so101"
    shutil.copytree(src, dst)
    text = (dst / "robot.yaml").read_text()
    i = text.index("  motor_units:\n")
    j = text.index("\nsensors:")
    (dst / "robot.yaml").write_text(text[:i] + "  motor_units: registry\n" + text[j:])
    derived = load_robot("so101", tmp_path).doc["base"]["motor_units"]
    assert {k: {"joint_deg": [float(x) for x in v["joint_deg"]], "motor": v["motor"]} for k, v in stated.items()} == derived
