"""Components: the folder format, bundles, the API's resolution of a bundle, and the control-side loader."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
from fixture_packages import TREE  # noqa: E402
os.environ["PACKAGES_DIR"] = str(TREE)

from robots_sim_api import catalog  # noqa: E402
from robots_sim_api.app import build_app  # noqa: E402
from robots_sim_api.runs import ArtifactStore, InMemoryRunStore  # noqa: E402
from robots_sim_contracts import component as cmp  # noqa: E402

from test_api import FakeLauncher, call  # noqa: E402

MANIFEST = """name: hold_pose
kind: policy
entrypoint: hold_pose.policy:make_policy
robots: [so101]
params: {gain: 1.0}
"""
POLICY = "def make_policy(robot, params, instruction):\n    return ('policy', robot['name'], params, instruction)\n"


def folder(tmp_path: Path, manifest: str = MANIFEST, policy: str = POLICY) -> Path:
    d = tmp_path / "hold_pose"
    (d / "hold_pose").mkdir(parents=True)
    (d / "component.yaml").write_text(manifest)
    (d / "hold_pose" / "__init__.py").write_text("")
    (d / "hold_pose" / "policy.py").write_text(policy)
    return d


def test_valid_folder_and_hash_is_content_only(tmp_path):
    d = folder(tmp_path)
    assert cmp.validate(d)["name"] == "hold_pose"
    h = cmp.bundle_hash(d)
    os.utime(d / "component.yaml", (1, 1))
    assert cmp.bundle_hash(d) == h
    (d / "hold_pose" / "policy.py").write_text(POLICY + "\n# edit\n")
    assert cmp.bundle_hash(d) != h


@pytest.mark.parametrize("change,expect", [
    (("name: hold_pose", "name: Bad Name"), "name"),
    (("entrypoint: hold_pose.policy:make_policy", "entrypoint: nothere.policy:make"), "not in the folder"),
    (("robots: [so101]", "robots: []"), "robots"),
    (("kind: policy", "kind: weird"), "kind"),
])
def test_manifest_errors(tmp_path, change, expect):
    with pytest.raises(cmp.ComponentError, match=expect):
        cmp.validate(folder(tmp_path, MANIFEST.replace(*change)))


def test_requirements_must_be_pinned_and_audit_is_a_lint(tmp_path):
    d = folder(tmp_path)
    (d / "requirements.txt").write_text("numpy==1.26.4\nrequests\n")
    with pytest.raises(cmp.ComponentError, match=r"requirements.txt:2.*pinned"):
        cmp.validate(d)
    (d / "requirements.txt").write_text("numpy==1.26.4\n")
    (d / "hold_pose" / "policy.py").write_text(POLICY + "import isaacsim\n")
    with pytest.raises(cmp.ComponentError, match=r"policy.py:\d+: simulator API import"):
        cmp.validate(d)


def test_symlinks_and_big_files_are_refused(tmp_path):
    d = folder(tmp_path)
    (d / "link").symlink_to("/etc/passwd")
    with pytest.raises(cmp.ComponentError, match="symbolic"):
        cmp.validate(d)
    (d / "link").unlink()
    (d / "big.bin").write_bytes(b"0" * (cmp.MAX_FILE_BYTES + 1))
    with pytest.raises(cmp.ComponentError, match="weights belong"):
        cmp.validate(d)


class Bucket(ArtifactStore):
    def __init__(self, files: dict[str, str]):
        super().__init__("b")
        self.files = files

    def get_text(self, key):
        import yaml
        for suffix in ("component.yaml",):          # the fixtures give the YAML; the API reads the uploader's JSON
            if key.endswith("_manifest.json") and f"{key[:-len('_manifest.json')]}{suffix}" in self.files:
                return json.dumps(yaml.safe_load(self.files[f"{key[:-len('_manifest.json')]}{suffix}"]))
        return self.files.get(key)

    def put_json(self, key, data):
        pass

    def list_dirs(self, prefix, limit=200):
        return sorted({k[len(prefix):].split("/")[0] for k in self.files if k.startswith(prefix)})


def api(files):
    catalog._CACHE.update(at=0.0, data=None)
    store, launcher = InMemoryRunStore(), FakeLauncher()
    return build_app(store, launcher, Bucket(files)), store, launcher


BUNDLE = "a" * 32
RUN = {"robot": "so101", "scene": "leisaac_kitchen_orange", "task": "pick_orange", "episodes": 1, "seed": 1,
       "component": {"bundle": BUNDLE, "params": {"gain": 2.0}, "git": {"url": "https://x/y.git", "commit": "c0ffee"}}}


def test_a_run_names_a_bundle_and_records_it():
    app, _, launcher = api({f"sources/{BUNDLE}/component.yaml": MANIFEST})
    code, run = call(app, "POST", "/v1/runs", RUN)
    assert code == 202, run
    assert run["controller"] == "component" and run["component"]["git"]["commit"] == "c0ffee"
    env = launcher.launched[0][1]
    assert env["CONTROLLER"] == "component" and env["COMPONENT_BUNDLE"] == BUNDLE
    assert env["COMPONENT_ENTRY"] == "hold_pose.policy:make_policy" and env["COMPONENT_RUNTIME"] == "policy"
    assert '"gain": 2.0' in env["COMPONENT_PARAMS"]


def test_refusals():
    app, *_ = api({f"sources/{BUNDLE}/component.yaml": MANIFEST})
    assert call(app, "POST", "/v1/runs", {**RUN, "component": {"bundle": "b" * 32}})[1]["error"].startswith("component bundle")
    assert "not a hash" in call(app, "POST", "/v1/runs", {**RUN, "component": {"bundle": "../x"}})[1]["error"]
    assert "drives ['so101']" in call(app, "POST", "/v1/runs", {**RUN, "robot": "rover", "scene": "warehouse_demo",
                                                               "task": "waypoint_nav"})[1]["error"]
    assert "params must be among" in call(app, "POST", "/v1/runs",
                                          {**RUN, "component": {"bundle": BUNDLE, "params": {"nope": 1}}})[1]["error"]
    assert "own model" in call(app, "POST", "/v1/runs", {**RUN, "model": "x"})[1]["error"]
    assert "control stack 'component'" in call(app, "POST", "/v1/runs", {**RUN, "controller": "smolvla"})[1]["error"]


def test_suite_of_two_components():
    other = "c" * 32
    app, store, _ = api({f"sources/{BUNDLE}/component.yaml": MANIFEST, f"sources/{other}/component.yaml": MANIFEST})
    code, s = call(app, "POST", "/v1/suites", {"scene": "leisaac_kitchen_orange", "task": "pick_orange", "robot": "so101",
                                              "episodes": 1, "seed": 3,
                                              "variants": [{"component": {"bundle": BUNDLE}}, {"component": {"bundle": other}}]})
    assert code == 202, s
    assert [r["label"] for r in s["runs"]] == [BUNDLE[:8], other[:8]]


def test_control_side_loader_fetches_checks_and_builds(tmp_path, monkeypatch):
    sys.path.insert(0, str(ROOT / "images" / "control"))
    from robots_sim_control import component_source as cs

    src = folder(tmp_path)
    bundle = cmp.bundle_hash(src)

    class S3:
        def get_paginator(self, _):
            return self

        def paginate(self, Bucket, Prefix):
            return [{"Contents": [{"Key": f"sources/{bundle}/{f}"} for f in cmp.bundle_files(src)]}]

        def download_file(self, bucket, key, dest):
            Path(dest).write_bytes((src / key.split(f"sources/{bundle}/")[1]).read_bytes())

    got = cs.fetch(bundle, tmp_path / "dl", S3(), "b")
    assert (got / "component.yaml").exists()
    fn = cs.load_factory(got, "hold_pose.policy:make_policy")
    assert fn(robot={"name": "so101"}, params={"gain": 1}, instruction="go") == ("policy", "so101", {"gain": 1}, "go")
    (tmp_path / "dl" / "hold_pose" / "policy.py").write_text("tampered = 1\n")      # the files no longer match the hash

    class Empty(S3):
        def paginate(self, Bucket, Prefix):
            return [{"Contents": []}]

    with pytest.raises(cmp.ComponentError, match="does not match"):
        cs.fetch(bundle, tmp_path / "dl", Empty(), "b")


class FakeBucket:
    """The API's ArtifactStore over a dict; a presigned PUT is accepted only for the content of its checksum, as S3
    does with ``x-amz-checksum-sha256``."""

    def __init__(self):
        self.objects: dict[str, bytes] = {}

    def get_text(self, key):
        return self.objects[key].decode() if key in self.objects else None

    def put_json(self, key, data):
        self.objects[key] = json.dumps(data).encode()

    def presign_put(self, key, sha256_hex):
        import base64
        return {"url": f"s3://b/{key}", "headers": {"x-amz-checksum-sha256": base64.b64encode(bytes.fromhex(sha256_hex)).decode()}}

    def checksum(self, key):
        import hashlib
        return (hashlib.sha256(self.objects[key]).hexdigest(), len(self.objects[key])) if key in self.objects else None

    def delete_key(self, key):
        self.objects.pop(key, None)


class InProcessUploader:
    """``sources.push``'s uploader wired to the API's upload functions, as ``Client`` wires it to the routes."""

    def __init__(self, bucket, user="u"):
        from robots_sim_api import components as api_cmp
        self.api, self.bucket, self.user, self.puts = api_cmp, bucket, user, 0

    def begin(self, body):
        return self.api.begin_upload(self.bucket, body, user=self.user)

    def put(self, url, headers, data):
        import base64
        import hashlib
        if base64.b64encode(hashlib.sha256(data).digest()).decode() != headers["x-amz-checksum-sha256"]:
            raise AssertionError("S3 would refuse: checksum mismatch")
        self.bucket.objects[url.removeprefix("s3://b/")] = data
        self.puts += 1

    def complete(self, bundle):
        return self.api.complete_upload(self.bucket, bundle, user=self.user)


def test_push_uploads_once_and_records_provenance(tmp_path):
    import subprocess

    from robots_sim_client import sources

    d = folder(tmp_path)
    for cmd in (["init", "-q"], ["add", "."], ["-c", "user.name=t", "-c", "user.email=t@x", "commit", "-qm", "c"]):
        subprocess.run(["git", "-C", str(tmp_path), *cmd], check=True)
    bucket = FakeBucket()
    up = InProcessUploader(bucket, user="ar-demo")
    r = sources.push(str(d), up)
    assert r["uploaded"] and r["git"]["path"] == "hold_pose" and not r["git"]["dirty"] and len(r["git"]["commit"]) == 40
    assert r["bundle"] == cmp.bundle_hash(d)                       # the API's hash of the digests is the folder's
    pre = f"sources/{r['bundle']}/"
    assert {pre + "component.yaml", pre + "_manifest.json", pre + "_provenance.json"} <= set(bucket.objects)
    assert pre + "_pending.json" not in bucket.objects
    assert json.loads(bucket.objects[pre + "_provenance.json"])["pushedBy"] == "ar-demo"
    puts = up.puts
    assert not sources.push(str(d), up)["uploaded"] and up.puts == puts   # the bundle exists: nothing uploaded
    (d / "extra.txt").write_text("x")
    assert sources.push(str(d), up)["git"]["dirty"]


def test_the_api_refuses_a_dishonest_upload(tmp_path):
    from robots_sim_api import components as api_cmp
    from robots_sim_api.router import ApiError

    from robots_sim_client import sources

    d = folder(tmp_path)
    bucket = FakeBucket()

    class Recorder(InProcessUploader):
        def begin(self, body):
            self.body = body
            return {"exists": True}

    rec = Recorder(bucket)
    sources.push(str(d), rec)
    good = rec.body
    bad_hash = {**good, "bundle": "0" * 32}
    with pytest.raises(ApiError, match="does not match"):
        api_cmp.begin_upload(bucket, bad_hash, user="u")
    for path in ("../x.py", "/etc/passwd", "a/./b", "_manifest.json", ".git/config"):
        files = [*good["files"], {"path": path, "size": 1, "sha256": "a" * 64}]
        with pytest.raises(ApiError):
            api_cmp.begin_upload(bucket, {**good, "files": files}, user="u")
    with pytest.raises(ApiError, match="robots"):
        api_cmp.begin_upload(bucket, {**good, "manifest": {**good["manifest"], "robots": []}}, user="u")
    # files missing or with other content: complete refuses and the bundle stays unlisted
    started = api_cmp.begin_upload(bucket, good, user="u")
    assert not started["exists"] and len(started["uploads"]) == len(good["files"])
    with pytest.raises(ApiError, match="incomplete"):
        api_cmp.complete_upload(bucket, good["bundle"], user="u")
    assert f"sources/{good['bundle']}/_manifest.json" not in bucket.objects
    with pytest.raises(ApiError) as e:
        api_cmp.complete_upload(bucket, "f" * 32, user="u")
    assert e.value.status == 404


def test_push_refuses_an_invalid_folder(tmp_path):
    from robots_sim_client import sources

    with pytest.raises(cmp.ComponentError):
        sources.push(str(folder(tmp_path, MANIFEST.replace("[so101]", "[]"))), InProcessUploader(FakeBucket()))
    with pytest.raises(cmp.ComponentError, match="git"):
        sources.push("git+", InProcessUploader(FakeBucket()))


def test_requirements_are_installed_once_then_come_from_the_cache(tmp_path, monkeypatch):
    sys.path.insert(0, str(ROOT / "images" / "control"))
    from robots_sim_control import component_source as cs

    class S3:
        class exceptions:
            class NoSuchKey(Exception):
                pass

        def __init__(self):
            self.objects = {}

        def get_object(self, Bucket, Key):
            if Key not in self.objects:
                raise self.exceptions.NoSuchKey()
            import io
            return {"Body": io.BytesIO(self.objects[Key])}

        def put_object(self, Bucket, Key, Body):
            self.objects[Key] = Body

    installs = []

    def fake_pip(cmd, check):
        target = Path(cmd[cmd.index("--target") + 1])
        (target / "somepkg").mkdir()
        (target / "somepkg" / "__init__.py").write_text("VALUE = 7\n")
        installs.append(cmd)

    s3 = S3()
    for n in range(2):
        root = tmp_path / f"c{n}"
        root.mkdir()
        (root / "requirements.txt").write_text("somepkg==1.0\n")
        target = cs.install_requirements(root, s3, "b", run=fake_pip)
        assert (target / "somepkg" / "__init__.py").read_text() == "VALUE = 7\n"
    assert len(installs) == 1 and len(s3.objects) == 1
    (tmp_path / "c2").mkdir()
    assert cs.install_requirements(tmp_path / "c2", s3, "b", run=fake_pip) is None       # no requirements: nothing to do
    assert cs.deps_key("a==1\n# x\n") == cs.deps_key("# y\na==1") != cs.deps_key("a==2")


def test_registry_link_checks_restated_values():
    import yaml

    from robots_sim_contracts.validate import Report, check_registry, registry_robot

    if registry_robot("so101") is None:
        pytest.skip("strands-robots is not installed")
    doc = yaml.safe_load((ROOT / "packages/robots/so101/robot.yaml").read_text())
    rep = Report()
    check_registry(rep, "so101", doc)
    assert not rep.errors, rep.errors
    bad = {**doc, "base": {**doc["base"], "joints": list(reversed(doc["base"]["joints"]))}}
    rep = Report()
    check_registry(rep, "so101", bad)
    assert any("base.joints" in e["message"] if isinstance(e, dict) else "base.joints" in str(e) for e in rep.errors)
    rep = Report()
    check_registry(rep, "so101", {**bad, "registry_overrides": {"base.joints": "reversed on purpose"}})
    assert not rep.errors
    gripper = {**doc, "base": {**doc["base"], "motor_units": {**doc["base"]["motor_units"],
                                                              "gripper": {"joint_deg": [-10, 100], "motor": [-100, 100]}}}}
    rep = Report()
    check_registry(rep, "so101", gripper)
    assert any("gripper" in str(e) for e in rep.errors)


def test_loaded_folder_must_match_what_the_run_was_validated_with():
    doc = {"name": "hold_pose", "entrypoint": "a.b:f", "robots": ["so101"]}
    cmp.check_loaded(doc, robot="so101", entry="a.b:f", runtime="policy")
    with pytest.raises(cmp.ComponentError, match="differs"):
        cmp.check_loaded(doc, robot="so101", entry="other:f", runtime="policy")
    with pytest.raises(cmp.ComponentError, match="drives"):
        cmp.check_loaded(doc, robot="rover", entry="a.b:f", runtime="policy")

def test_registry_limits_must_match_the_motor_unit_ranges():
    import yaml

    from robots_sim_contracts.validate import Report, check_registry, registry_limits_deg

    if registry_limits_deg("so101") is None:
        pytest.skip("strands-robots is not installed")
    doc = yaml.safe_load((ROOT / "packages/robots/so101/robot.yaml").read_text())
    units = {**doc["base"]["motor_units"], "elbow_flex": {"joint_deg": [-100, 120], "motor": [-100, 100]}}
    rep = Report()
    check_registry(rep, "so101", {**doc, "base": {**doc["base"], "motor_units": units}})
    assert any("elbow_flex.joint_deg" in str(e) for e in rep.errors)


def test_a_dataset_of_component_runs_lists_the_components():
    from robots_sim_api.datasets import _validate
    from robots_sim_api.runs import HEADER

    store = InMemoryRunStore()
    comp = {"bundle": BUNDLE, "name": "hold_pose", "git": {"url": "u", "commit": "c0ffee", "path": "p"}, "entry": "x"}
    store.put({"runId": "r1", "itemId": HEADER, "robot": "so101", "status": "succeeded", "recordDataset": True,
               "task": "lift_cube", "scene": "so101_table_lift", "controller": "component", "component": comp})
    store.put({"runId": "r1", "itemId": "ep-001", "episodeId": "ep-001", "status": "succeeded", "verdict": {"success": True}})
    catalog._CACHE.update(at=0.0, data=None)
    req = _validate(store, {"runs": ["r1"]})
    assert req["components"] == [{"bundle": BUNDLE, "name": "hold_pose", "git": comp["git"]}]


def test_a_strands_robots_recording_fits_the_simulated_arm():
    """A dataset recorded on a real SO-101 with strands-robots (``Robot.run(record=...)``) has the features robots-sim's
    SO-101 exports, so it trains here and its model is evaluated here without conversion."""
    pytest.importorskip("strands_robots")
    import numpy as np
    from strands_robots.description import Description
    from strands_robots.recording.features import features_from
    from strands_robots.types import Observation

    from robots_sim_contracts.hub import robot_fit

    d = Description.load("so101")
    cams = {"front": np.zeros((480, 640, 3), np.uint8), "wrist": np.zeros((480, 640, 3), np.uint8)}
    from strands_robots.types import JointState
    z = np.zeros(6)
    obs = Observation(t=0.0, joints=JointState(names=d.action_keys, positions=z, velocities=z, efforts=z), images=cams)
    feats = {k: {**v, "shape": list(v["shape"])} for k, v in features_from(obs, d.action_keys).items()}
    catalog._CACHE.update(at=0.0, data=None)
    spec = catalog.dataset_summary(catalog.get("robots", "so101")["doc"])
    assert robot_fit(feats, spec) == []


def test_list_pushed_components():
    other = "d" * 32
    app, *_ = api({f"sources/{BUNDLE}/component.yaml": MANIFEST,
                   f"sources/{BUNDLE}/_provenance.json": json.dumps({"git": {"commit": "c0ffee"}, "pushedAt": "2026-01-02T00:00:00Z"}),
                   f"sources/{other}/component.yaml": MANIFEST.replace("[so101]", "[go2]")})
    code, body = call(app, "GET", "/v1/components")
    assert code == 200 and {c["bundle"] for c in body["items"]} == {BUNDLE, other}
    code, body = call(app, "GET", "/v1/components?robot=so101")
    assert [c["bundle"] for c in body["items"]] == [BUNDLE] and body["items"][0]["git"]["commit"] == "c0ffee"


def test_a_suite_mixes_a_component_and_a_catalog_model():
    app, *_ = api({f"sources/{BUNDLE}/component.yaml": MANIFEST})
    code, s = call(app, "POST", "/v1/suites", {"scene": "leisaac_kitchen_orange", "task": "pick_orange", "robot": "so101",
                                              "controller": "smolvla", "episodes": 1, "seed": 3,
                                              "variants": [{"label": "mine", "component": {"bundle": BUNDLE}},
                                                           {"label": "ref", "model": "smolvla_pickorange_15k"}]})
    assert code == 202, s
    assert {r["label"]: r["controller"] for r in s["runs"]} == {"mine": "component", "ref": "smolvla"}


CONTROLLER = """name: my_nav
kind: controller
entrypoint: my_nav.stack:main
robots: [rover, so101]
"""


def test_a_controller_component_drives_a_mobile_robot():
    app, _, launcher = api({f"sources/{BUNDLE}/component.yaml": CONTROLLER})
    code, run = call(app, "POST", "/v1/runs", {"robot": "rover", "scene": "warehouse_demo", "task": "waypoint_nav",
                                              "episodes": 1, "seed": 1, "component": {"bundle": BUNDLE}})
    assert code == 202, run
    env = launcher.launched[0][1]
    assert env["CONTROLLER"] == "component" and env["COMPONENT_KIND"] == "controller" and env["COMPONENT_RUNTIME"] == "default"
    app, *_ = api({f"sources/{BUNDLE}/component.yaml": MANIFEST.replace("[so101]", "[so101, rover]")})
    code, err = call(app, "POST", "/v1/runs", {"robot": "rover", "scene": "warehouse_demo", "task": "waypoint_nav",
                                              "episodes": 1, "seed": 1, "component": {"bundle": BUNDLE}})
    assert code == 400 and "kind controller" in err["error"]


def test_controller_component_manifest(tmp_path):
    d = folder(tmp_path, CONTROLLER.replace("my_nav.stack", "hold_pose.policy"))
    assert cmp.validate(d)["kind"] == "controller" and cmp.runtime_of(cmp.validate(d)) == "default"
    with pytest.raises(cmp.ComponentError, match="runs in"):
        cmp.validate(folder(tmp_path / "x", CONTROLLER.replace("my_nav.stack", "hold_pose.policy") + "runtime: vla\n"))


@pytest.mark.parametrize("name", ["hold_pose", "greedy_waypoints", "bc_state", "torch_probe", "pick_place_expert"])
def test_examples_validate(name):
    assert cmp.validate(ROOT / "examples" / "components" / name)["name"] == name


def test_engine_mujoco_runs_an_arm_policy_component_on_fargate():
    app, _, launcher = api({f"sources/{BUNDLE}/component.yaml": MANIFEST})
    body = {"robot": "so101", "scene": "so101_table_lift", "task": "lift_cube", "episodes": 2, "seed": 1,
            "component": {"bundle": BUNDLE}, "params": {"ENGINE": "mujoco"}}
    code, run = call(app, "POST", "/v1/runs", body)
    assert code == 202, run
    assert launcher.launched[0][1]["ENGINE"] == "mujoco"
    # a place task runs in its scene's MuJoCo version; a scene without one is refused
    code, run = call(app, "POST", "/v1/runs", {**body, "task": "pick_orange", "scene": "leisaac_kitchen_orange"})
    assert code == 202, run
    code, err = call(app, "POST", "/v1/runs", {**body, "task": "pick_orange", "scene": "so101_table_lift"})
    assert code == 400 and "MuJoCo version" in err["error"]
    # a LeRobot checkpoint of the SmolVLA stack runs too (on the CPU, in the larger engine task)
    code, run = call(app, "POST", "/v1/runs", {k: v for k, v in body.items() if k != "component"}
                     | {"controller": "smolvla", "task": "pick_orange", "scene": "leisaac_kitchen_orange"})
    assert code == 202, run
    env = launcher.launched[-1][1]
    assert env["ENGINE"] == "mujoco" and env["MODEL"] == "smolvla_pickorange_15k" and "COMPONENT_BUNDLE" not in env
    from robots_sim_api.runs import engine_size
    assert engine_size(env) == {"cpu": 8192, "memory": 16384} and engine_size({"COMPONENT_BUNDLE": "b", "MODEL": "m"})["cpu"] == 2048
    assert run["estimate"]["usd"] > 0


def test_a_mujoco_checkpoint_run_infers_on_the_gpu_host_unless_asked_for_cpu():
    app, _, launcher = api({f"sources/{BUNDLE}/component.yaml": MANIFEST})
    body = {"robot": "so101", "scene": "leisaac_kitchen_orange", "task": "pick_orange", "episodes": 2, "seed": 1,
            "controller": "smolvla", "params": {"ENGINE": "mujoco"}}
    code, gpu = call(app, "POST", "/v1/runs", body)
    assert code == 202, gpu
    assert launcher.launched[-1][1]["ENGINE_HOST"] == "gpu" and "g4dn.xlarge" in gpu["estimate"]["basis"]
    code, cpu = call(app, "POST", "/v1/runs", {**body, "params": {"ENGINE": "mujoco", "ENGINE_HOST": "cpu"}})
    assert code == 202, cpu
    assert launcher.launched[-1][1]["ENGINE_HOST"] == "cpu" and "Fargate" in cpu["estimate"]["basis"]
    # a component runs on Fargate unless it records a dataset (the cameras then render on the GPU host) or asks
    comp = {k: v for k, v in {**body, "component": {"bundle": BUNDLE}, "task": "lift_cube",
                              "scene": "so101_table_lift"}.items() if k != "controller"}
    assert call(app, "POST", "/v1/runs", comp)[0] == 202 and "ENGINE_HOST" not in launcher.launched[-1][1]
    assert call(app, "POST", "/v1/runs", {**comp, "recordDataset": True})[0] == 202
    assert launcher.launched[-1][1]["ENGINE_HOST"] == "gpu"
    assert call(app, "POST", "/v1/runs", {**comp, "params": {"ENGINE": "mujoco", "ENGINE_HOST": "gpu"}})[0] == 202
    # ENGINE_HOST means nothing to an Isaac run
    code, err = call(app, "POST", "/v1/runs", {**body, "params": {"ENGINE_HOST": "cpu"}})
    assert code == 400 and "ENGINE=mujoco" in err["error"]


def test_mujoco_engine_launch_uses_the_fargate_task():
    from robots_sim_api.runs import EcsLauncher

    class ECS:
        def run_task(self, **kw):
            self.kw = kw
            return {"tasks": [{"taskArn": "arn:t"}]}

    ecs = ECS()
    la = EcsLauncher("c", "robots-sim-run", ["s"], ["g"], client=ecs,
                     mujoco={"taskDefinition": "robots-sim-mujoco", "container": "engine", "subnets": ["s1"],
                             "securityGroups": ["g1"]})
    assert la.launch("r1", {"ENGINE": "mujoco", "RUN_ID": "r1", "CONTROL_TOKEN": "x"}) == {"ecsTaskArn": "arn:t"}
    assert ecs.kw["taskDefinition"] == "robots-sim-mujoco"
    env = {e["name"] for e in ecs.kw["overrides"]["containerOverrides"][0]["environment"]}
    assert "RUN_ID" in env and "CONTROL_TOKEN" not in env


def test_mujoco_engine_launch_on_the_gpu_host_uses_the_gpu_task_and_capacity():
    from robots_sim_api.runs import EcsLauncher

    class ECS:
        def run_task(self, **kw):
            self.kw = kw
            return {"tasks": [{"taskArn": "arn:g"}]}

    ecs = ECS()
    m = {"taskDefinition": "robots-sim-mujoco", "container": "engine", "subnets": ["s1"], "securityGroups": ["g1"],
         "gpuTaskDefinition": "robots-sim-mujoco-gpu", "gpuCapacityProvider": "ctl-gpu"}
    la = EcsLauncher("c", "robots-sim-run", ["s"], ["g"], client=ecs, mujoco=m)
    assert la.launch("r1", {"ENGINE": "mujoco", "ENGINE_HOST": "gpu", "MODEL": "m", "RUN_ID": "r1"}) == {"ecsTaskArn": "arn:g"}
    assert ecs.kw["taskDefinition"] == "robots-sim-mujoco-gpu"
    assert ecs.kw["capacityProviderStrategy"] == [{"capacityProvider": "ctl-gpu", "weight": 1}]
    assert "cpu" not in ecs.kw["overrides"] and "assignPublicIp" not in ecs.kw["networkConfiguration"]["awsvpcConfiguration"]
    la.launch("r2", {"ENGINE": "mujoco", "ENGINE_HOST": "cpu", "MODEL": "m", "RUN_ID": "r2"})
    assert ecs.kw["taskDefinition"] == "robots-sim-mujoco" and ecs.kw["overrides"]["cpu"] == "8192"


def test_mujoco_engine_scores_episodes_into_the_run(monkeypatch, tmp_path):
    pytest.importorskip("mujoco")
    pytest.importorskip("strands_robots")
    import yaml
    sys.path.insert(0, str(ROOT / "images" / "control"))
    from robots_sim_contracts.instances import make_instances
    from robots_sim_contracts.mujoco_world import run_episode, supports
    from robots_sim_contracts.packages import load_scene, load_task

    robot_doc = yaml.safe_load((ROOT / "packages/robots/so101/robot.yaml").read_text())
    task = load_task("lift_cube", ROOT / "packages")
    assert supports(robot_doc, task.doc) is None
    inst = make_instances(task, load_scene("so101_table_lift", ROOT / "packages"), seed=1, count=1)[0]

    from strands_robots import Policy

    class Hold(Policy):
        hz = 30.0

        def act(self, obs, *, instruction=None):
            return None

    v = run_episode(inst, robot_doc, task.doc, lambda instruction: Hold())
    assert v["success"] is False and v["engine"] == "mujoco" and v["episodeSimS"] >= 20 and v["failureReason"]


def test_a_mujoco_run_is_priced_as_its_fargate_task():
    from robots_sim_contracts.pricing import run_cost

    c = run_cost({"params": {"ENGINE": "mujoco"}}, seconds=3600)
    assert c["usd"] == round(2 * 0.04656 + 8 * 0.00511, 2) and "Fargate" in c["basis"]
    g = run_cost({"params": {"ENGINE": "mujoco", "ENGINE_HOST": "gpu"}, "model": "m"}, seconds=3600)
    from robots_sim_contracts.pricing import usd
    assert g["usd"] == usd("g4dn.xlarge", 3600) and g["instanceType"] == "g4dn.xlarge"


import numpy as np  # noqa: E402

from robots_sim_contracts.packages import load_robot, load_scene, load_task  # noqa: E402

PACKAGES = ROOT / "packages"          # the repository's packages: the jaw pads are fetched there (scripts/fetch_assets.py)
PRIVILEGED = MANIFEST.replace("name: hold_pose", "name: expert").replace("robots: [so101]", "robots: [so101]\nprivileged: true")


def test_a_privileged_component_runs_only_on_the_mujoco_engine():
    """A policy that reads the world's true object poses (a scripted expert) must never drive an Isaac run, where the
    control stack sees only the robot's own sensors."""
    app, _, launcher = api({f"sources/{BUNDLE}/component.yaml": PRIVILEGED})
    body = {"robot": "so101", "scene": "leisaac_kitchen_orange", "task": "pick_orange", "episodes": 1, "seed": 1,
            "component": {"bundle": BUNDLE}}
    code, err = call(app, "POST", "/v1/runs", body)
    assert code == 400 and "privileged" in err["error"] and "ENGINE=mujoco" in err["error"]
    code, run = call(app, "POST", "/v1/runs", {**body, "params": {"ENGINE": "mujoco"}})
    assert code == 202, run
    env = launcher.launched[-1][1]
    assert env["COMPONENT_PRIVILEGED"] == "1" and env["ENGINE"] == "mujoco"
    assert cmp.check_manifest({**cmp.parse_manifest(PRIVILEGED), "privileged": "yes"})
    assert cmp.check_manifest({**cmp.parse_manifest(PRIVILEGED), "kind": "controller", "entrypoint": "a.b:c"})


def test_robot_cameras_become_mujoco_cameras():
    """robot.yaml's ROS optical pose (+Z forward, +Y down) and pinhole become a MuJoCo camera (-Z forward, +Y up) with
    the vertical field of view of the image: the front camera's frame matches Isaac's (checked against a frame)."""
    from robots_sim_contracts.mujoco_world import camera_args

    robot = load_robot("so101", PACKAGES)
    front = next(c for c in robot.doc["sensors"]["cameras"] if c["name"] == "front")
    a = camera_args(front)
    assert a["size"] == (640, 480) and a["position"] == (0.0, -0.5, 0.6)
    assert abs(a["fov"] - 52.9) < 0.2                                   # 67.1 deg across 640 px -> 52.9 deg across 480
    w, x, y, z = a["orientation"]
    q = np.array(front["pose"]["quat_wxyz"])
    # q * (0, 1, 0, 0): a half turn about the camera's own X axis
    assert np.allclose([w, x, y, z], [-q[1], q[0], q[3], -q[2]], atol=1e-9)


def test_the_scripted_expert_picks_the_oranges_in_mujoco():
    """PickOrange in the kitchen's MuJoCo version (the arm with jaw pads): the privileged expert puts every orange on the
    plate and returns to rest, scored by the platform's own scorer."""
    pytest.importorskip("strands_robots")
    pytest.importorskip("mujoco")
    from robots_sim_contracts.instances import make_instances
    from robots_sim_contracts.mujoco_arm import pads_dir
    from robots_sim_contracts.mujoco_world import run_episode

    robot = load_robot("so101", PACKAGES)
    if pads_dir(robot.doc, PACKAGES) is None:
        pytest.skip("the SO-101's jaw pads are not fetched (scripts/fetch_assets.py)")
    sys.path.insert(0, str(ROOT / "examples" / "components" / "pick_place_expert"))
    from pick_place_expert.policy import make_policy

    scene, task = load_scene("leisaac_kitchen_orange", PACKAGES), load_task("pick_orange", PACKAGES)
    inst = make_instances(task, scene, seed=42, count=2)[1]
    params = cmp.parse_manifest((ROOT / "examples/components/pick_place_expert/component.yaml").read_text())["params"]
    v = run_episode(inst, robot.doc, task.doc,
                    lambda instruction, world=None: make_policy({}, params, instruction, world=world),
                    scene_doc=scene.doc, scene_dir=scene.dir, packages=PACKAGES)
    assert v["success"], v
    assert v["engine"] == "mujoco" and v["itemsInContainer"] == 3 and v["endedAtRest"]
    assert v["durationS"] < 60


def test_cameras_render_only_when_the_policy_asks_for_frames():
    """A chunk policy (a VLA) asks for camera frames only when its queue is empty: a MuJoCo place episode renders them
    then, not on every control step (rendering is most of a CPU episode's time)."""
    pytest.importorskip("strands_robots")
    pytest.importorskip("mujoco")
    from strands_robots import Policy
    from strands_robots.policy.requirements import Requirements

    from robots_sim_contracts.instances import make_instances
    from robots_sim_contracts.mujoco_world import run_episode

    robot = load_robot("so101", PACKAGES)
    scene, task = load_scene("leisaac_kitchen_orange", PACKAGES), load_task("pick_orange", PACKAGES)
    inst = {**make_instances(task, scene, seed=1, count=1)[0], "timeout_s": 2.0}
    seen = {"steps": 0, "frames": 0}

    class EveryFifty(Policy):
        units, hz = "rad", 60.0

        def requirements(self):
            return Requirements(images={"front": None, "wrist": None}, state_dim=6)

        def needs_observation(self, *, instruction=None):
            return seen["steps"] % 50 == 0

        def act(self, obs, *, instruction=None):
            seen["frames"] += bool(obs.images)
            seen["steps"] += 1
            return None

    v = run_episode(inst, robot.doc, task.doc, lambda instruction: EveryFifty(), scene_doc=scene.doc,
                    scene_dir=scene.dir, packages=PACKAGES)
    assert seen["steps"] >= 100 and v["timedOut"]
    assert seen["frames"] == -(-seen["steps"] // 50)                 # once per 50 steps, never every step


def test_inference_settings_are_run_params():
    app, _, launcher = api({})
    body = {"robot": "so101", "scene": "leisaac_kitchen_orange", "task": "pick_orange", "episodes": 1, "seed": 1,
            "controller": "smolvla", "params": {"ACTION_STEPS": 25, "INSTRUCTION": "  Grab orange   and place into plate "}}
    code, run = call(app, "POST", "/v1/runs", body)
    assert code == 202, run
    env = launcher.launched[-1][1]
    assert env["ACTION_STEPS"] == "25" and env["INSTRUCTION"] == "Grab orange and place into plate"
    for bad in ({"ACTION_STEPS": 0}, {"ACTION_STEPS": 2.5}, {"INSTRUCTION": ""}, {"INSTRUCTION": "x" * 301}):
        assert call(app, "POST", "/v1/runs", {**body, "params": bad})[0] == 400, bad
    from robots_sim_runner.control_task import FORWARD          # the Isaac control task passes them to the stack

    assert {"ACTION_STEPS", "INSTRUCTION"} <= set(FORWARD)


def test_a_mujoco_runs_launch_timeline_has_the_engines_steps():
    from robots_sim_api.progress import launch_progress

    h = {"runId": "r", "status": "running", "phase": "episodes", "createdAt": "2026-01-01T00:00:00Z", "robot": "so101",
         "scene": "leisaac_kitchen_orange", "task": "pick_orange", "episodes": 20, "params": {"ENGINE": "mujoco"},
         "startedAt": "2026-01-01T00:01:10Z", "episodesStartedAt": "2026-01-01T00:01:40Z"}
    lp = launch_progress(h, {"done": 3, "total": 20}, now=1767225800.0)
    assert [s["id"] for s in lp["steps"]] == ["capacity", "images", "packages", "episodes"]
    assert lp["steps"][0]["label"] == "Fargate task" and lp["steps"][-1]["status"] == "active"
    assert "3 of 20" in lp["current"]["detail"] and "Isaac" not in json.dumps(lp)
    g = launch_progress({**h, "params": {"ENGINE": "mujoco", "ENGINE_HOST": "gpu"}, "instanceType": "g4dn.xlarge"},
                        {"done": 0, "total": 20}, now=1767225800.0)
    assert g["steps"][0]["label"] == "GPU instance: g4dn.xlarge"


def test_suites_and_costs_add_up_numbers_as_dynamodb_returns_them():
    """DynamoDB returns every number as a Decimal: a suite's estimate and GET /v1/costs must still add them up."""
    from decimal import Decimal

    def dec(v):
        if isinstance(v, float):
            return Decimal(str(v))
        if isinstance(v, dict):
            return {k: dec(x) for k, x in v.items()}
        if isinstance(v, list):
            return [dec(x) for x in v]
        return v

    class DecimalStore(InMemoryRunStore):
        def get_run(self, run_id):
            return [dec(i) for i in super().get_run(run_id)]

        def list_items(self, item_id):
            return [dec(i) for i in super().list_items(item_id)]

    catalog._CACHE.update(at=0.0, data=None)
    store, launcher = DecimalStore(), FakeLauncher()
    app = build_app(store, launcher, Bucket({f"sources/{BUNDLE}/component.yaml": MANIFEST}))
    code, s = call(app, "POST", "/v1/suites", {"scene": "leisaac_kitchen_orange", "task": "pick_orange", "robot": "so101",
                                              "episodes": 1, "seed": 3, "params": {"ENGINE": "mujoco"},
                                              "variants": [{"component": {"bundle": BUNDLE}, "label": "a"},
                                                           {"controller": "smolvla", "label": "b"}]})
    assert code == 202, s
    code, costs = call(app, "GET", "/v1/costs")
    assert code == 200 and costs["activeUsd"] > 0


def test_search_run_params_reach_the_engine_and_the_estimate_follows_the_timeout_scale():
    app, _, launcher = api({})
    body = {"robot": "so101", "scene": "leisaac_kitchen_orange", "task": "pick_orange", "episodes": 4, "seed": 1,
            "controller": "smolvla", "params": {"ENGINE": "mujoco", "STALL_STOP_S": 20, "VISUAL_RANDOMISATION": 0.5}}
    code, run = call(app, "POST", "/v1/runs", body)
    assert code == 202, run
    env = launcher.launched[-1][1]
    assert env["STALL_STOP_S"] == "20.0" and env["VISUAL_RANDOMISATION"] == "0.5"
    for bad in ({"STALL_STOP_S": 1}, {"STALL_STOP_S": 500}, {"VISUAL_RANDOMISATION": -1}, {"VISUAL_RANDOMISATION": 5}):
        assert call(app, "POST", "/v1/runs", {**body, "params": {"ENGINE": "mujoco", **bad}})[0] == 400, bad
    full = call(app, "POST", "/v1/runs", {**body, "params": {"ENGINE": "mujoco"}})[1]["estimate"]["usd"]
    half = call(app, "POST", "/v1/runs", {**body, "params": {"ENGINE": "mujoco", "EPISODE_TIMEOUT_SCALE": 0.5}})[1]["estimate"]["usd"]
    assert half < full


def test_a_privileged_component_may_relabel_a_learner_on_the_mujoco_engine_only():
    """DAgger: the expert component runs with a model: the engine hands the model to it, on the GPU host."""
    app, _, launcher = api({f"sources/{BUNDLE}/component.yaml": PRIVILEGED, f"sources/{'b' * 32}/component.yaml": MANIFEST})
    body = {"robot": "so101", "scene": "leisaac_kitchen_orange", "task": "pick_orange", "episodes": 2, "seed": 1,
            "component": {"bundle": BUNDLE}, "model": "smolvla_pickorange_15k", "params": {"ENGINE": "mujoco"}}
    code, run = call(app, "POST", "/v1/runs", {**body, "recordDataset": True})
    assert code == 202, run
    env = launcher.launched[-1][1]
    assert env["COMPONENT_BUNDLE"] == BUNDLE and env["MODEL"] == "smolvla_pickorange_15k" and env["ENGINE_HOST"] == "gpu"
    assert run["estimate"]["usd"] > 0 and run["model"] == "smolvla_pickorange_15k"
    code, err = call(app, "POST", "/v1/runs", {**body, "component": {"bundle": "b" * 32}})        # not privileged
    assert code == 400 and "brings its own model" in err["error"]
    code, err = call(app, "POST", "/v1/runs", {**body, "params": {}})                           # not on MuJoCo
    assert code == 400
    code, err = call(app, "POST", "/v1/runs", {**body, "model": "nope"})
    assert code == 400


def test_the_pick_one_orange_task_is_in_the_catalog_and_runs_on_the_same_scene():
    app, _, launcher = api({})
    code, run = call(app, "POST", "/v1/runs", {"robot": "so101", "scene": "leisaac_kitchen_orange", "task": "pick_one_orange",
                                               "episodes": 3, "seed": 1, "controller": "smolvla",
                                               "params": {"ENGINE": "mujoco"}})
    assert code == 202, run
    assert run["task"] == "pick_one_orange" and len(run["episodes"]) == 3
    assert [o["name"] for o in run["episodes"][0]["instance"]["objects"]] == ["Orange001", "Plate"]


def test_items_placed_is_a_dense_metric_with_a_paired_test():
    from robots_sim_contracts.stats import aggregate, compare_runs

    def ep(i, placed, ok=False):
        return {"index": i, "verdict": {"success": ok, "itemsInContainer": placed, "itemsTotal": 3,
                                        "itemsEverInContainer": ["a"] * placed}}
    a = [ep(i, 1 + i % 2) for i in range(20)]                                # 1.5 per episode, no full round
    b = [ep(i, 0) for i in range(20)]
    m = aggregate([e["verdict"] for e in a])
    assert m["successRate"] == 0.0 and m["itemsPlacedMean"] == 1.5 and m["itemsPlacedFraction"] == 0.5
    assert m["itemsPlacedCI95"][0] < 1.5 < m["itemsPlacedCI95"][1] and m["itemsEverMean"] == 1.5
    r = compare_runs(a, b)
    assert r["verdict"] == "no difference" and r["pMcNemar"] == 1.0              # success sees nothing...
    assert r["items"]["meanDiff"] == 1.5 and r["items"]["moreA"] == 20 and r["items"]["pSign"] < 0.001   # ...items do
    assert aggregate([{"success": True, "durationS": 3}])["episodes"] == 1 and "itemsPlacedMean" not in aggregate(
        [{"success": True}])                                                     # a task without items has none


def test_a_suite_may_have_one_variant_and_upload_names_the_web_apps_artifacts(tmp_path):
    app, _, launcher = api({})
    code, s = call(app, "POST", "/v1/suites", {"scene": "leisaac_kitchen_orange", "task": "pick_orange", "robot": "so101",
                                              "episodes": 1, "seed": 3, "variants": [{"controller": "smolvla", "label": "x"}]})
    assert code == 202 and [r["label"] for r in s["runs"]] == ["x"], s
    assert call(app, "POST", "/v1/suites", {"scene": "leisaac_kitchen_orange", "task": "pick_orange", "robot": "so101",
                                           "episodes": 1, "variants": []})[0] == 400
    sys.path.insert(0, str(ROOT / "images" / "control"))
    from robots_sim_control.mujoco_engine import upload_episode

    puts, files = {}, []

    class S3:
        def put_object(self, Bucket, Key, Body, ContentType):
            puts[Key] = Body

        def upload_file(self, path, bucket, key, ExtraArgs=None):
            files.append(key)

    class Video:
        def save(self, path):
            path.write_bytes(b"mp4")
            return path
    keys = upload_episode(S3(), "b", "r1", "ep-001", None, [{"type": "episode_start", "t": 0}], {"success": False}, Video())
    assert keys == {"video": "runs/r1/ep-001/camera.mp4", "trace": "runs/r1/ep-001/trace.jsonl",
                    "verdict": "runs/r1/ep-001/verdict.json"}
    assert files == ["runs/r1/ep-001/camera.mp4"] and "runs/r1/ep-001/trace.jsonl" in puts
