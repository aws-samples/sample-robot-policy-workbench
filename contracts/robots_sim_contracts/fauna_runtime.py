"""The runtime of a Fauna deploy bundle: what the Sprout robot's custom-motor-control service does with one.

A bundle (``policy.onnx``, ``settings.json``, ``metadata.json``; contract in fauna-lab's ``deploy/README.md``) holds
the whole policy graph: observation normalisation, history, action scaling and current limiting are inside it.
The runtime only has to compute the observations the robot computes, feed them with the carried state, and read
``motor_targets``, ``stiffness`` and ``damping`` back, every 20 ms. This module does that, in plain NumPy and ONNX
Runtime, with no Isaac Sim, ROS or PyTorch import, so that the same code runs in:

- the locomotion evaluator inside the RL job (it scores the exported graph, not the PyTorch actor),
- the Sprout firmware adapter in the simulator (design §5.15),
- any second physics engine.

Nothing here trusts the trainer: ``load_bundle`` checks the files itself (it does not import fauna-lab; a test ties its
constants to fauna-lab's validator when that is installed) and refuses graphs that use operators outside the standard
ONNX domains, or weights stored outside the bundle folder.

Design decision: the command filter constant is not part of the public contract ("the operator command after an
exponential moving average"). ``RuntimeConfig.command_ema_alpha`` is therefore a parameter; 1.0 means no filtering. Ask
Fauna for the robot's value and set it where the evaluator is configured.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import numpy as np

BUNDLE_SCHEMA_VERSION = 1
CONTROL_DT_S = 0.02
ROBOT_GENERATIONS = frozenset({"sprout"})
# the observations the robot computes (fauna_lab.deploy.bundle.DEPLOY_RUNTIME_OBS)
DEPLOY_RUNTIME_OBS = frozenset(
    {"base_ang_vel", "projected_gravity", "joint_pos", "joint_vel", "velocity_commands", "measured_total_current"})
REQUIRED_OUTPUTS = ("motor_targets", "stiffness", "damping")
CARRY_OUTPUT_PREFIX = "updated_"
ONNX_FILE, ONNX_DATA_FILE = "policy.onnx", "policy.onnx.data"
SETTINGS_FILE, METADATA_FILE = "settings.json", "metadata.json"
# ONNX operator domains a bundle may use: the standard ones. A custom domain is code the robot would have to ship.
ALLOWED_OP_DOMAINS = frozenset({"", "ai.onnx"})
MAX_ONNX_BYTES = 256 * 1024 * 1024          # a policy of a few MB is normal; this only stops absurd files


class BundleError(ValueError):
    """The bundle breaks the contract; ``problems`` lists every reason found."""

    def __init__(self, bundle_dir: Path | str, problems: list[str]) -> None:
        self.problems = list(problems)
        super().__init__(f"{bundle_dir} is not a usable Fauna bundle:\n" + "\n".join(f"  - {p}" for p in self.problems))


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and np.isfinite(v)


@dataclass(frozen=True)
class RuntimeConfig:
    """What the bundle does not say."""

    command_ema_alpha: float = 1.0       # 1.0: the command is used as given (no filter)
    max_abs_obs: float = 1.0e4           # a non-finite or absurd observation is a simulator bug: fail loudly


@dataclass
class Bundle:
    path: Path
    settings: dict
    metadata: dict
    onnx_path: Path
    graph_inputs: dict[str, list]            # name -> shape (None or str for a dynamic dimension)
    graph_outputs: list[str]

    @property
    def joint_names(self) -> list[str]:
        return list(self.settings["policy_joint_names"])

    @property
    def default_pose(self) -> np.ndarray:
        return np.asarray(self.settings["default_pose"], dtype=np.float32)

    @property
    def policy_inputs(self) -> list[str]:
        return list(self.settings["policy_inputs"])

    @property
    def carry(self) -> dict[str, list[int]]:
        return {k: list(v) for k, v in (self.settings.get("carry") or {}).items()}

    @property
    def command_ranges(self) -> dict[str, list[float]]:
        return {k: list(self.settings[k]) for k in ("vx_range", "vy_range", "wz_range")}


def _graph_info(onnx_path: Path) -> tuple[dict[str, list], list[str], set[str], list[str]]:
    import onnx
    model = onnx.load(str(onnx_path), load_external_data=False)
    inits = {i.name for i in model.graph.initializer}
    ins: dict[str, list] = {}
    for i in model.graph.input:
        if i.name in inits:
            continue
        dims = []
        for d in i.type.tensor_type.shape.dim:
            dims.append(int(d.dim_value) if d.HasField("dim_value") else (d.dim_param or None))
        ins[i.name] = dims
    outs = [o.name for o in model.graph.output]
    domains = {n.domain for n in model.graph.node}
    domains |= {o.domain for o in model.opset_import}
    ext = []
    for t in model.graph.initializer:
        if t.data_location == 1:                                   # EXTERNAL
            loc = next((e.value for e in t.external_data if e.key == "location"), "")
            ext.append(loc)
    return ins, outs, domains, ext


def load_bundle(bundle_dir: str | Path, *, robot_generation: str = "sprout") -> Bundle:
    """Read and check a bundle. Raises :class:`BundleError` with every problem found."""
    d = Path(bundle_dir)
    problems: list[str] = []
    for f in (SETTINGS_FILE, METADATA_FILE, ONNX_FILE):
        if not (d / f).is_file():
            problems.append(f"{f} is missing")
    if problems:
        raise BundleError(d, problems)
    try:
        settings = json.loads((d / SETTINGS_FILE).read_text())
        metadata = json.loads((d / METADATA_FILE).read_text())
    except json.JSONDecodeError as e:
        raise BundleError(d, [f"unreadable JSON: {e}"]) from e
    if not isinstance(settings, dict) or not isinstance(metadata, dict):
        raise BundleError(d, ["settings.json and metadata.json must hold JSON objects"])

    if settings.get("bundle_schema_version") != BUNDLE_SCHEMA_VERSION:
        problems.append(f"bundle_schema_version is {settings.get('bundle_schema_version')!r}; the runtime supports "
                        f"{BUNDLE_SCHEMA_VERSION}")
    dt = settings.get("control_dt")
    if not _is_num(dt) or abs(dt - CONTROL_DT_S) > 1e-9:
        problems.append(f"control_dt is {dt!r}; policies step every {CONTROL_DT_S} s")
    gen = settings.get("robot_generation")
    if gen not in ROBOT_GENERATIONS or gen != robot_generation:
        problems.append(f"robot_generation is {gen!r}; expected {robot_generation!r}")
    if settings.get("use_onnx") is False:
        problems.append("use_onnx is false; only ONNX policies run")
    names = settings.get("policy_joint_names")
    if not (isinstance(names, list) and names and all(isinstance(n, str) and n for n in names)):
        problems.append("policy_joint_names must be a non-empty list of names")
        names = []
    elif len(set(names)) != len(names):
        problems.append("policy_joint_names has duplicates")
    for k in ("default_pose", "default_pose_kp", "default_pose_kd"):
        v = settings.get(k)
        if not (isinstance(v, list) and all(_is_num(x) for x in v)):
            problems.append(f"{k} must be a list of finite numbers")
        elif names and len(v) != len(names):
            problems.append(f"{k} has {len(v)} entries for {len(names)} joints")
        elif k != "default_pose" and any(x < 0 for x in v):
            problems.append(f"{k} has a negative gain")
    for k in ("vx_range", "vy_range", "wz_range"):
        v = settings.get(k)
        if not (isinstance(v, list) and len(v) >= 2 and all(_is_num(x) for x in v) and v[0] <= v[-1]):
            problems.append(f"{k} must be an ordered list of finite numbers")
    scale = settings.get("joint_pos_action_scale", 0.25)
    if not (_is_num(scale) and scale > 0):
        problems.append("joint_pos_action_scale must be positive")
    inputs = settings.get("policy_inputs")
    if not (isinstance(inputs, list) and all(isinstance(i, str) for i in inputs)):
        problems.append("policy_inputs must be a list of names")
        inputs = []
    else:
        unknown = sorted(set(inputs) - DEPLOY_RUNTIME_OBS)
        if unknown:
            problems.append(f"policy_inputs {unknown} are not observations the robot computes")
        if len(set(inputs)) != len(inputs):
            problems.append("policy_inputs has duplicates")
    outputs = settings.get("policy_outputs")
    if not (isinstance(outputs, list) and all(isinstance(o, str) for o in outputs)):
        problems.append("policy_outputs must be a list of names")
        outputs = []
    else:
        miss = [o for o in REQUIRED_OUTPUTS if o not in outputs]
        if miss:
            problems.append(f"policy_outputs is missing {miss}")
    carry = settings.get("carry") or {}
    if not isinstance(carry, dict) or not all(
            isinstance(v, list) and v and all(isinstance(x, int) and x > 0 for x in v) for v in carry.values()):
        problems.append("carry must map each carried tensor to a list of positive dimensions")
        carry = {}

    onnx_path = d / ONNX_FILE
    if onnx_path.stat().st_size > MAX_ONNX_BYTES:
        problems.append(f"policy.onnx is larger than {MAX_ONNX_BYTES} bytes")
    graph_in: dict[str, list] = {}
    graph_out: list[str] = []
    if not problems:
        try:
            graph_in, graph_out, domains, external = _graph_info(onnx_path)
        except Exception as e:  # noqa: BLE001 - a corrupt file is a bundle problem, not a crash
            raise BundleError(d, [f"policy.onnx cannot be read: {e}"]) from e
        bad = sorted(domains - ALLOWED_OP_DOMAINS)
        if bad:
            problems.append(f"policy.onnx uses operator domains {bad}; only the standard ONNX domain is allowed")
        for loc in external:
            if loc != ONNX_DATA_FILE:
                problems.append(f"policy.onnx stores weights in {loc!r}; only {ONNX_DATA_FILE} next to it is allowed")
        fed = set(inputs) | set(carry)
        for n in sorted(fed - set(graph_in)):
            problems.append(f"settings.json feeds {n!r}, which is not an input of policy.onnx")
        for n in sorted(set(graph_in) - fed):
            problems.append(f"policy.onnx input {n!r} is neither in policy_inputs nor a carry")
        for n in outputs:
            if n not in graph_out:
                problems.append(f"policy_outputs names {n!r}, which is not an output of policy.onnx")
        for k in carry:
            if f"{CARRY_OUTPUT_PREFIX}{k}" not in graph_out:
                problems.append(f"carry {k!r} has no {CARRY_OUTPUT_PREFIX}{k} output in policy.onnx")
    for fname, key in ((ONNX_FILE, "onnx_sha256"), (ONNX_DATA_FILE, "onnx_data_sha256")):
        p = d / fname
        want = metadata.get(key)
        if not p.exists():
            if want is not None:
                problems.append(f"metadata.json records {key} but {fname} is missing")
        elif want is None:
            problems.append(f"metadata.json is missing {key}")
        elif want != file_sha256(p):
            problems.append(f"{fname} does not match metadata.json {key}")
    if problems:
        raise BundleError(d, problems)
    return Bundle(d, settings, metadata, onnx_path, graph_in, graph_out)


def projected_gravity(quat_wxyz: np.ndarray) -> np.ndarray:
    """The world gravity direction (0, 0, -1) in the body frame, from the IMU orientation (w, x, y, z), shape (..., 3)."""
    q = np.asarray(quat_wxyz, dtype=np.float64)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    # third row of the world-to-body rotation, negated: R^T (0, 0, -1)
    gx = -2.0 * (x * z - w * y)
    gy = -2.0 * (y * z + w * x)
    gz = -(1.0 - 2.0 * (x * x + y * y))
    return np.stack([gx, gy, gz], axis=-1).astype(np.float32)


@dataclass
class StepResult:
    motor_targets: np.ndarray            # (B, n_joints), absolute joint positions in policy_joint_names order
    stiffness: np.ndarray
    damping: np.ndarray
    extras: dict[str, np.ndarray] = field(default_factory=dict)   # every other declared output (telemetry)


class BundleRunner:
    """Runs a bundle for ``batch`` robots in lockstep. One call to :meth:`step` is one 20 ms policy step."""

    def __init__(self, bundle: Bundle, batch: int = 1, config: RuntimeConfig | None = None, *,
                 providers: tuple[str, ...] = ("CPUExecutionProvider",)) -> None:
        import onnxruntime as ort
        self.bundle, self.batch, self.config = bundle, int(batch), config or RuntimeConfig()
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        self.session = ort.InferenceSession(str(bundle.onnx_path), opts, providers=list(providers))
        shapes = bundle.graph_inputs
        # a graph exported for one robot has a fixed batch of 1: run it once per robot
        first = [s[0] for s in shapes.values() if s]
        self._batched = all(not isinstance(d, int) for d in first) if first else True
        self._fixed_batch = next((d for d in first if isinstance(d, int)), None)
        if not self._batched and self._fixed_batch not in (1, self.batch):
            raise BundleError(bundle.path, [f"policy.onnx has a fixed batch of {self._fixed_batch}; asked for {self.batch}"])
        if not self._batched and self._fixed_batch == self.batch and self.batch != 1:
            self._batched = True
        self.n = len(bundle.joint_names)
        self.reset()

    def reset(self, which: np.ndarray | None = None) -> None:
        """Zero the carried state and the command filter (all robots, or the ones in the boolean mask ``which``)."""
        carry = self.bundle.carry
        if which is None or not hasattr(self, "_carry"):
            self._carry = {k: np.zeros((self.batch, *dims[1:]) if dims[0] == 1 else (self.batch, *dims), np.float32)
                           for k, dims in carry.items()}
            self._cmd = np.zeros((self.batch, 3), np.float32)
            self._cmd_init = np.zeros(self.batch, bool)
        else:
            m = np.asarray(which, bool)
            for v in self._carry.values():
                v[m] = 0.0
            self._cmd[m] = 0.0
            self._cmd_init[m] = False

    def observe(self, *, joint_pos: np.ndarray, joint_vel: np.ndarray, base_ang_vel: np.ndarray,
                projected_gravity: np.ndarray, command: np.ndarray,
                measured_total_current: np.ndarray | None = None) -> dict[str, np.ndarray]:
        """The robot's observations from sensor values. ``joint_pos`` is absolute, in ``policy_joint_names`` order."""
        a = self.config.command_ema_alpha
        cmd = np.asarray(command, np.float32).reshape(self.batch, 3)
        first = ~self._cmd_init
        self._cmd = np.where(first[:, None], cmd, a * cmd + (1.0 - a) * self._cmd).astype(np.float32)
        self._cmd_init[:] = True
        obs = {
            "joint_pos": (np.asarray(joint_pos, np.float32).reshape(self.batch, self.n) - self.bundle.default_pose),
            "joint_vel": np.asarray(joint_vel, np.float32).reshape(self.batch, self.n),
            "base_ang_vel": np.asarray(base_ang_vel, np.float32).reshape(self.batch, 3),
            "projected_gravity": np.asarray(projected_gravity, np.float32).reshape(self.batch, 3),
            "velocity_commands": self._cmd.copy(),
        }
        if measured_total_current is not None:
            obs["measured_total_current"] = np.asarray(measured_total_current, np.float32).reshape(self.batch, 1)
        return obs

    def step(self, obs: Mapping[str, np.ndarray]) -> StepResult:
        feed_all: dict[str, np.ndarray] = {}
        for name in self.bundle.policy_inputs:
            if name not in obs:
                raise KeyError(f"the bundle needs the observation {name!r}")
            v = np.asarray(obs[name], np.float32).reshape(self.batch, -1)
            if not np.all(np.isfinite(v)) or np.max(np.abs(v)) > self.config.max_abs_obs:
                raise FloatingPointError(f"observation {name!r} is not finite or out of range")
            feed_all[name] = v
        for k, v in self._carry.items():
            feed_all[k] = v
        want = list(self.bundle.graph_outputs)
        if self._batched:
            out = dict(zip(want, self.session.run(want, feed_all)))
        else:
            rows = [dict(zip(want, self.session.run(want, {k: v[i:i + 1] for k, v in feed_all.items()})))
                    for i in range(self.batch)]
            out = {k: np.concatenate([r[k] for r in rows], axis=0) for k in want}
        for k in self._carry:
            self._carry[k] = np.asarray(out[f"{CARRY_OUTPUT_PREFIX}{k}"], np.float32).reshape(self._carry[k].shape)
        res = StepResult(*(np.asarray(out[k], np.float32).reshape(self.batch, -1) for k in REQUIRED_OUTPUTS))
        for k in self.bundle.settings.get("policy_outputs") or []:
            if k not in REQUIRED_OUTPUTS:
                res.extras[k] = np.asarray(out[k], np.float32).reshape(self.batch, -1)
        for name in REQUIRED_OUTPUTS:
            arr = getattr(res, name)
            if arr.shape[1] != self.n:
                raise BundleError(self.bundle.path, [f"{name} has {arr.shape[1]} values for {self.n} joints"])
        if not all(np.all(np.isfinite(getattr(res, n))) for n in REQUIRED_OUTPUTS):
            raise FloatingPointError("the policy returned a non-finite motor command")
        return res


def order_joints(names: list[str], values: np.ndarray, bundle: Bundle) -> np.ndarray:
    """Values given in ``names`` order, rearranged to the bundle's ``policy_joint_names`` order (last axis)."""
    idx = {n: i for i, n in enumerate(names)}
    missing = [n for n in bundle.joint_names if n not in idx]
    if missing:
        raise KeyError(f"joints missing from the simulator's list: {missing}")
    return np.asarray(values)[..., [idx[n] for n in bundle.joint_names]]
