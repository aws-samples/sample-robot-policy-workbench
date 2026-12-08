"""The Fauna bundle runtime (contracts/robots_sim_contracts/fauna_runtime.py): loading, checks, stepping, carry."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")
from onnx import TensorProto, helper, numpy_helper  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "contracts"))
from robots_sim_contracts import fauna_runtime as fr  # noqa: E402

JOINTS = ["left_hip_pitch_joint", "left_knee_joint"]
INPUTS = ["base_ang_vel", "projected_gravity", "joint_pos", "joint_vel", "velocity_commands"]
DEFAULT = [0.1, -0.2]


def _vi(name, dims, dtype=TensorProto.FLOAT):
    return helper.make_tensor_value_info(name, dtype, dims)


def _graph(path: Path, *, batch=1, domain: str = "", extra_input: str | None = None) -> None:
    """motor_targets = default + joint_pos * 2 + 0.01 * carry; updated_last_actions = last_actions + 1."""
    b = batch if batch else "B"
    ins = [_vi(n, [b, 3 if n != "joint_pos" and n != "joint_vel" else 2]) for n in INPUTS]
    ins.append(_vi("last_actions", [b, 2]))
    if extra_input:
        ins.append(_vi(extra_input, [b, 1]))
    consts = [numpy_helper.from_array(np.array(DEFAULT, np.float32), "default"),
              numpy_helper.from_array(np.array(2.0, np.float32), "two"),
              numpy_helper.from_array(np.array(0.01, np.float32), "cs"),
              numpy_helper.from_array(np.array(1.0, np.float32), "one"),
              numpy_helper.from_array(np.array([30.0, 30.0], np.float32), "kp"),
              numpy_helper.from_array(np.array([1.0, 2.0], np.float32), "kd")]
    nodes = [
        helper.make_node("Mul", ["joint_pos", "two"], ["jp2"]),
        helper.make_node("Mul", ["last_actions", "cs"], ["la"]),
        helper.make_node("Add", ["jp2", "la"], ["t0"]),
        helper.make_node("Add", ["t0", "default"], ["motor_targets"]),
        helper.make_node("Add", ["last_actions", "one"], ["updated_last_actions"]),
        helper.make_node("Mul", ["joint_pos", "one"], ["actions"]),
        helper.make_node("Add", ["kp", "joint_pos"], ["stiffness"]),
        helper.make_node("Add", ["kd", "joint_pos"], ["damping"]),
    ]
    if domain:
        nodes.append(helper.make_node("Foo", ["joint_pos"], ["foo"], domain=domain))
    outs = [_vi(n, [b, 2]) for n in ("motor_targets", "stiffness", "damping", "actions", "updated_last_actions")]
    g = helper.make_graph(nodes, "policy", ins, outs, initializer=consts)
    opsets = [helper.make_opsetid("", 17)] + ([helper.make_opsetid(domain, 1)] if domain else [])
    m = helper.make_model(g, opset_imports=opsets)
    m.ir_version = 9
    onnx.save(m, str(path))


def _bundle(tmp_path: Path, *, batch=1, settings_over=None, metadata_over=None, **gkw) -> Path:
    d = tmp_path / "bundle"
    d.mkdir()
    _graph(d / "policy.onnx", batch=batch, **gkw)
    settings = {
        "bundle_schema_version": 1, "control_dt": 0.02, "robot_generation": "sprout", "use_onnx": True,
        "policy_inputs": INPUTS, "carry": {"last_actions": [1, 2]},
        "policy_outputs": ["actions", "motor_targets", "stiffness", "damping"],
        "policy_joint_names": JOINTS, "default_pose": DEFAULT, "default_pose_kp": [30, 30], "default_pose_kd": [1, 2],
        "joint_pos_action_scale": 0.25, "vx_range": [-0.5, 0.5], "vy_range": [-0.5, 0.5], "wz_range": [-1, 1],
    }
    settings.update(settings_over or {})
    meta = {"onnx_sha256": fr.file_sha256(d / "policy.onnx")}
    meta.update(metadata_over or {})
    (d / "settings.json").write_text(json.dumps(settings))
    (d / "metadata.json").write_text(json.dumps(meta))
    return d


def _obs(r: fr.BundleRunner, q, cmd=(0.3, 0.0, 0.0)):
    b = r.batch
    return r.observe(joint_pos=np.tile(q, (b, 1)), joint_vel=np.zeros((b, 2)), base_ang_vel=np.zeros((b, 3)),
                     projected_gravity=np.tile([0, 0, -1.0], (b, 1)), command=np.tile(cmd, (b, 1)))


def test_load_and_step_with_carry(tmp_path):
    r = fr.BundleRunner(fr.load_bundle(_bundle(tmp_path)))
    q = np.array([0.1, -0.2], np.float32) + np.array([0.05, -0.1], np.float32)      # joint_pos obs = (0.05, -0.1)
    o = _obs(r, q)
    assert np.allclose(o["joint_pos"], [[0.05, -0.1]], atol=1e-6)
    s1 = r.step(o)
    assert np.allclose(s1.motor_targets, np.array(DEFAULT) + 2 * np.array([0.05, -0.1]), atol=1e-6)
    s2 = r.step(o)            # the carry is now 1.0: + 0.01
    assert np.allclose(s2.motor_targets - s1.motor_targets, 0.01, atol=1e-6)
    assert np.allclose(s2.stiffness, [30.05, 29.9], atol=1e-5)
    assert "actions" in s2.extras
    r.reset()
    assert np.allclose(r.step(o).motor_targets, s1.motor_targets)


def test_batch_of_fixed_batch_graph_runs_per_robot(tmp_path):
    r = fr.BundleRunner(fr.load_bundle(_bundle(tmp_path)), batch=3)
    s = r.step(_obs(r, [0.1, -0.2]))
    assert s.motor_targets.shape == (3, 2)
    r.step(_obs(r, [0.1, -0.2]))
    r.reset(np.array([True, False, False]))
    s = r.step(_obs(r, [0.1, -0.2]))
    assert np.allclose(s.motor_targets[0], DEFAULT) and np.allclose(s.motor_targets[1], np.array(DEFAULT) + 0.02)


def test_dynamic_batch_graph_runs_once(tmp_path):
    r = fr.BundleRunner(fr.load_bundle(_bundle(tmp_path, batch=0, settings_over={"carry": {"last_actions": [1, 2]}})),
                        batch=4)
    assert r._batched
    assert r.step(_obs(r, [0.1, -0.2])).motor_targets.shape == (4, 2)


def test_command_filter_and_first_step(tmp_path):
    r = fr.BundleRunner(fr.load_bundle(_bundle(tmp_path)), config=fr.RuntimeConfig(command_ema_alpha=0.5))
    assert np.allclose(_obs(r, [0.1, -0.2], (1.0, 0, 0))["velocity_commands"], [[1.0, 0, 0]])     # first step: as given
    assert np.allclose(_obs(r, [0.1, -0.2], (0.0, 0, 0))["velocity_commands"], [[0.5, 0, 0]])
    assert np.allclose(_obs(r, [0.1, -0.2], (0.0, 0, 0))["velocity_commands"], [[0.25, 0, 0]])


@pytest.mark.parametrize("over,needle", [
    ({"bundle_schema_version": 2}, "bundle_schema_version"),
    ({"control_dt": 0.01}, "control_dt"),
    ({"robot_generation": "other"}, "robot_generation"),
    ({"policy_inputs": INPUTS + ["base_lin_vel"]}, "not observations the robot computes"),
    ({"policy_outputs": ["actions", "motor_targets"]}, "missing"),
    ({"default_pose_kp": [30, -1]}, "negative gain"),
    ({"default_pose": [0.1]}, "default_pose has 1 entries"),
    ({"vx_range": [0.5, -0.5]}, "vx_range"),
    ({"carry": {"other": [1, 2]}}, "not an input"),
])
def test_settings_problems_are_all_reported(tmp_path, over, needle):
    with pytest.raises(fr.BundleError) as e:
        fr.load_bundle(_bundle(tmp_path, settings_over=over))
    assert needle in str(e.value)


def test_hash_mismatch_and_missing_files(tmp_path):
    d = _bundle(tmp_path)
    meta = json.loads((d / "metadata.json").read_text())
    meta["onnx_sha256"] = "0" * 64
    (d / "metadata.json").write_text(json.dumps(meta))
    with pytest.raises(fr.BundleError, match="does not match metadata.json"):
        fr.load_bundle(d)
    (d / "settings.json").unlink()
    with pytest.raises(fr.BundleError, match="settings.json is missing"):
        fr.load_bundle(d)


def test_graph_input_not_fed_is_refused(tmp_path):
    with pytest.raises(fr.BundleError, match="neither in policy_inputs nor a carry"):
        fr.load_bundle(_bundle(tmp_path, extra_input="privileged_thing"))


def test_custom_operator_domain_is_refused(tmp_path):
    with pytest.raises(fr.BundleError, match="operator domains"):
        fr.load_bundle(_bundle(tmp_path, domain="com.evil"))


def test_external_data_outside_the_bundle_is_refused(tmp_path):
    d = _bundle(tmp_path)
    m = onnx.load(str(d / "policy.onnx"))
    t = m.graph.initializer[0]
    t.data_location = TensorProto.EXTERNAL
    for k, v in (("location", "../elsewhere.bin"), ("offset", "0"), ("length", "8")):
        e = t.external_data.add()
        e.key, e.value = k, v
    t.ClearField("raw_data")
    onnx.save(m, str(d / "policy.onnx"))
    meta = json.loads((d / "metadata.json").read_text())
    meta["onnx_sha256"] = fr.file_sha256(d / "policy.onnx")
    (d / "metadata.json").write_text(json.dumps(meta))
    with pytest.raises(fr.BundleError, match="stores weights in"):
        fr.load_bundle(d)


def test_non_finite_observation_and_missing_observation(tmp_path):
    r = fr.BundleRunner(fr.load_bundle(_bundle(tmp_path)))
    o = _obs(r, [0.1, -0.2])
    bad = dict(o, joint_vel=np.array([[np.nan, 0.0]], np.float32))
    with pytest.raises(FloatingPointError):
        r.step(bad)
    with pytest.raises(KeyError):
        r.step({k: v for k, v in o.items() if k != "joint_vel"})


def test_projected_gravity_matches_rotation():
    assert np.allclose(fr.projected_gravity(np.array([1.0, 0, 0, 0])), [0, 0, -1], atol=1e-6)
    s = np.sqrt(0.5)
    # a 90 degree roll about x: the body's y axis points up, so gravity is (0, -1, 0) in the body frame
    assert np.allclose(fr.projected_gravity(np.array([s, s, 0, 0])), [0, -1, 0], atol=1e-6)
    assert np.allclose(fr.projected_gravity(np.array([s, 0, s, 0])), [1, 0, 0], atol=1e-6)     # pitch 90 deg: nose down


def test_order_joints():
    class _B:
        joint_names = ["a", "b"]
    out = fr.order_joints(["b", "x", "a"], np.array([[2.0, 9.0, 1.0]]), _B())
    assert np.allclose(out, [[1.0, 2.0]])
    with pytest.raises(KeyError):
        fr.order_joints(["a"], np.array([1.0]), _B())


def test_constants_match_fauna_lab_when_installed():
    deploy = pytest.importorskip("fauna_lab.deploy")
    assert fr.DEPLOY_RUNTIME_OBS == set(deploy.DEPLOY_RUNTIME_OBS)
    assert fr.BUNDLE_SCHEMA_VERSION == deploy.BUNDLE_SCHEMA_VERSION and fr.CONTROL_DT_S == deploy.CONTROL_DT_S
