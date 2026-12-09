"""Render probe: play a Sprout checkpoint with the demo schedule and measure, frame by frame, whether the picture shows the robot
where the physics puts it (dev tool; dev/demo-video-recording.md, wiki/concepts/render-side-verification.md).

    isaaclab.sh -p fauna_render_probe.py --config <yaml> --load-model <checkpoint> --out <dir> --headless
                 [--capture kit|sensor|newton_gl] [--steps N] [--video] [--flush] [--rtx-sensors] [Isaac Lab launcher flags]

Per frame it logs the robot's root position from the physics, the Fabric world matrix of the root link and of a visual mesh
under it, the USD transform of the root link, and, from an instance-id segmentation of the same render product, how many pixels
the renderer drew of the robot and where. ``result.json`` holds the metrics and a verdict; ``contact.png`` six frames with the
projected root (red) and the drawn robot's centroid (green). One process is one variant: Kit settings are fixed when the app
starts, so the matrix runner (fauna_render_probe_matrix.py) starts one process per variant.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

FAUNA = Path(os.environ.get("FAUNA_LAB_PATH", "/opt/fauna-lab"))
sys.path.insert(0, str(FAUNA / "scripts"))

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--config", required=True)
parser.add_argument("--load-model", required=True)
parser.add_argument("--out", required=True)
parser.add_argument("--capture", choices=["kit", "sensor", "newton_gl"], default="kit")
parser.add_argument("--steps", type=int, default=300, help="control steps to play (50 per second)")
parser.add_argument("--video", action="store_true", help="declare video intent to the Kit launcher (it then keeps the viewport)")
parser.add_argument("--flush", action="store_true", help="sim.render() and one app update before each capture (Isaac Lab's own test)")
parser.add_argument("--rtx-sensors", action="store_true", help="set /isaaclab/render/rtx_sensors after the env is built (Isaac Lab's test)")
parser.add_argument("--renderer-camera", action="store_true",
                    help="also move the renderer's camera (set_kit_renderer_camera_view), as fauna-lab c2457d8's recorder does")
parser.add_argument("--headless", action="store_true", dest="fauna_headless")
from isaaclab.app import AppLauncher  # noqa: E402

AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.fauna_headless:
    os.environ["HEADLESS"] = "1"          # fauna-lab and Isaac Lab 3 read headless from the environment
args.enable_cameras = args.capture != "newton_gl"
# as fauna-lab c2457d8's _app.launch: Kit telemetry's startup tasks run serially (a startup segfault otherwise)
args.kit_args = f"{args.kit_args or ''} --/exts/omni.kit.telemetry/skipDeferredStartup=true".strip()
simulation_app = AppLauncher(args).app

import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

import fauna_common  # noqa: E402
from fauna_render_check import H, W, WARMUP_FRAMES, project, verdict  # noqa: E402
from fauna_lab.envs.config_overrides import apply_overrides  # noqa: E402
from fauna_lab.envs.launchers import InferenceLauncher  # noqa: E402

OUT = Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)
CFG = yaml.safe_load(Path(args.config).read_text())
EYE_OFF = (-1.0, -4.0, 1.6)          # the demo's pinned camera, from the robot's start (fauna_video.py)
LOOK_OFF = (1.2, 0.0, 0.4)

# fauna_common's, on an image that has them (the probe also runs on older images, which lack them)
COMMAND_OVERRIDES = getattr(fauna_common, "COMMAND_OVERRIDES", None) or {
    "commands.base_velocity.heading_command": False,
    "commands.base_velocity.resampling_time_range": (1.0e7, 1.0e7),
    "commands.base_velocity.rel_standing_envs": 0.0,
    "commands.base_velocity.rel_turning_envs": 0.0,
    "commands.base_velocity.rel_lateral_envs": 0.0,
    "commands.base_velocity.rel_forward_backward_envs": 0.0,
}


def log(msg: str) -> None:
    print(f"[probe] {msg}", flush=True)


def _has(cfg, path: str) -> bool:
    obj = cfg
    for part in path.split("."):
        if not hasattr(obj, part):
            return False
        obj = getattr(obj, part)
    return True


class _Launcher(InferenceLauncher):
    def _load_env_agent_cfg(self) -> None:
        super()._load_env_agent_cfg()
        apply_overrides(self._env_cfg, {k: v for k, v in COMMAND_OVERRIDES.items() if _has(self._env_cfg, k)})
        if args.capture == "sensor":
            import isaaclab.sim as sim_utils
            from isaaclab.sensors import CameraCfg

            self._env_cfg.scene.demo_cam = CameraCfg(
                prim_path="{ENV_REGEX_NS}/DemoCam", update_period=0.0, width=W, height=H,
                data_types=["rgb", "instance_id_segmentation_fast"], colorize_instance_id_segmentation=False,
                spawn=sim_utils.PinholeCameraCfg(focal_length=18.0, horizontal_aperture=20.955, clipping_range=(0.05, 200.0)),
                offset=CameraCfg.OffsetCfg(pos=(0.0, 0.0, 0.0), rot=(1.0, 0.0, 0.0, 0.0), convention="world"))
        elif args.capture == "newton_gl":
            from isaaclab_visualizers.newton import NewtonGLVisualizerCfg

            cur = self._env_cfg.sim.visualizer_cfgs
            cur = [] if cur is None else (cur if isinstance(cur, list) else [cur])
            self._env_cfg.sim.visualizer_cfgs = [*cur, NewtonGLVisualizerCfg(headless=True, window_width=W, window_height=H,
                                                                              streaming_view=False)]


# ---------------------------------------------------------------------------------------------------------------- settings
SETTING_KEYS = [
    "/app/useFabricSceneDelegate", "/rtx/hydra/readTransformsFromFabricInRenderDelegate", "/renderer/scenePartitioning/enabled",
    "/rtx/scenePartitioning/showAllPartitionsByDefault", "/physics/fabricUpdateTransformations", "/physics/fabricUseGPUInterop",
    "/physics/updateToUsd", "/physics/suppressReadback", "/isaaclab/render/rtx_sensors", "/isaaclab/render/offscreen",
    "/isaaclab/has_gui", "/rtx-transient/hydra/geometrystreaming/active", "/app/renderer/waitIdle", "/omni/replicator/asyncRendering",
    "/renderer/multiGpu/enabled", "/rtx/rendermode",
]
SETTING_BRANCHES = ["/rtx", "/rtx-transient", "/app/usdrt", "/physics", "/renderer", "/isaaclab", "/app/hydra", "/UJITSO",
                    "/persistent/rtx", "/app/viewport", "/exts/omni.kit.hydra_texture"]
SETTING_WORDS = ("stream", "partition", "fabric", "readtransforms", "delegate", "updatetousd", "readback", "rtx_sensors",
                 "waitidle", "async", "hydra")


def _flatten(prefix: str, value, out: dict) -> None:
    if isinstance(value, dict):
        for k, v in value.items():
            _flatten(f"{prefix}/{k}", v, out)
    else:
        out[prefix] = value


def dump_settings(tag: str) -> dict:
    import carb.settings

    s = carb.settings.get_settings()
    picked = {k: s.get(k) for k in SETTING_KEYS}
    flat: dict = {}
    for b in SETTING_BRANCHES:
        try:
            v = s.get(b)
        except Exception:  # noqa: BLE001
            v = None
        if v is not None:
            _flatten(b, v, flat)
    matched = {k: v for k, v in flat.items() if any(w in k.lower() for w in SETTING_WORDS)}
    out = {"picked": picked, "matched": {k: (v if isinstance(v, (bool, int, float, str, type(None))) else str(v))
                                         for k, v in sorted(matched.items())}}
    (OUT / f"settings_{tag}.json").write_text(json.dumps(out, indent=1, default=str))
    log(f"settings[{tag}] " + json.dumps(picked, default=str))
    return out


# ---------------------------------------------------------------------------------------------------------------- the scene
def _robot_paths(stage, robot) -> tuple[str, str | None, str | None]:
    """(robot root prim, its first rigid body, a visual mesh under that body) of env 0."""
    from pxr import Usd, UsdPhysics

    root = str(robot.cfg.prim_path).replace("{ENV_REGEX_NS}", "/World/envs/env_0")
    import re
    root = re.sub(r"env_(\[\^/\]\+|\.\*)", "env_0", root)
    body = mesh = None
    prim = stage.GetPrimAtPath(root)
    for p in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()):
        if body is None and p.HasAPI(UsdPhysics.RigidBodyAPI):
            body = str(p.GetPath())
            for q in Usd.PrimRange(p, Usd.TraverseInstanceProxies()):
                if q.GetTypeName() == "Mesh":
                    mesh = str(q.GetPath())
                    break
            break
    return root, body, mesh


class Probe:
    def __init__(self, env, capture: str):
        from pxr import UsdUtils

        self.env = env
        self.capture = capture
        self.robot = env.scene["robot"]
        self.stage = env.sim.stage
        self.root, self.body, self.mesh = _robot_paths(self.stage, self.robot)
        self.stage_id = UsdUtils.StageCache.Get().GetId(self.stage).ToLongInt()
        self.p0 = self.robot.data.root_pos_w[0].detach().cpu().tolist()
        self.eye = tuple(self.p0[i] + EYE_OFF[i] for i in range(3))
        self.look = tuple(self.p0[i] + LOOK_OFF[i] for i in range(3))
        self.vis = None
        self.cam = None
        self.seg = None
        self.cam_path = None
        self.frames_f = (OUT / "frames.jsonl").open("w")
        self.small: list[np.ndarray] = []
        self.rows: list[dict] = []
        self.writer = None
        self.i = 0
        self.top_labels = None
        log(f"robot {self.root} body {self.body} mesh {self.mesh} start {[round(x, 2) for x in self.p0]} capture {capture}")
        if capture in ("kit", "newton_gl"):
            want = "kit" if capture == "kit" else "newton_gl"
            vis = [v for v in (getattr(env.sim, "visualizers", None) or [])
                   if getattr(v.cfg, "visualizer_type", None) == want and hasattr(v, "render_rgb_array")]
            if not vis:
                raise RuntimeError(f"no {want} visualizer: {[getattr(v.cfg, 'visualizer_type', '?') for v in env.sim.visualizers]}")
            self.vis = vis[0]
            self.cam_path = getattr(self.vis, "_controlled_camera_path", None) or "/OmniverseKit_Persp"
        else:
            self.cam = env.scene["demo_cam"]
            self.cam.set_world_poses_from_view(torch.tensor([self.eye], device=env.device, dtype=torch.float32),
                                               torch.tensor([self.look], device=env.device, dtype=torch.float32))
            self.cam_path = "/World/envs/env_0/DemoCam"

    # -- reads of each layer -----------------------------------------------------------------------------------------------
    def _fabric_t(self, path: str | None):
        if not path:
            return None
        try:
            from usdrt import Usd as RtUsd

            st = RtUsd.Stage.Attach(self.stage_id)
            a = st.GetPrimAtPath(path).GetAttribute("omni:fabric:worldMatrix")
            m = a.Get() if a else None
            if m is None:
                return None
            try:
                t = m.ExtractTranslation()
                return [float(t[0]), float(t[1]), float(t[2])]
            except AttributeError:
                return [float(m[3][0]), float(m[3][1]), float(m[3][2])]
        except Exception as e:  # noqa: BLE001
            return f"err: {e}"[:120]

    def _usd_t(self, path: str | None):
        if not path:
            return None
        from pxr import Usd, UsdGeom

        try:
            m = UsdGeom.Xformable(self.stage.GetPrimAtPath(path)).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            t = m.ExtractTranslation()
            return [float(t[0]), float(t[1]), float(t[2])]
        except Exception as e:  # noqa: BLE001
            return f"err: {e}"[:120]

    def _intrinsics(self):
        from pxr import UsdGeom

        try:
            c = UsdGeom.Camera(self.stage.GetPrimAtPath(self.cam_path))
            return float(c.GetFocalLengthAttr().Get()), float(c.GetHorizontalApertureAttr().Get())
        except Exception:  # noqa: BLE001
            return None

    def project(self, p):
        """Pixel (u, v) of world point p through the pinned camera (pinhole, square pixels, horizontal aperture fit)."""
        intr = self._intrinsics()
        if intr is None:
            return None
        return project(p, self.eye, self.look, *intr)

    def _partitions(self) -> dict:
        out = {}
        for name, path, attr in (("env_0", "/World/envs/env_0", "primvars:omni:scenePartition"),
                                 ("camera", self.cam_path, "omni:scenePartition")):
            try:
                a = self.stage.GetPrimAtPath(path).GetAttribute(attr)
                out[name] = a.Get() if a and a.HasAuthoredValue() else None
            except Exception as e:  # noqa: BLE001
                out[name] = f"err: {e}"[:80]
        return out

    # -- one frame --------------------------------------------------------------------------------------------------------
    def _render(self):
        """(rgb HxWx3 uint8, segmentation HxW int or None, idToLabels or None)."""
        if args.flush:
            import omni.kit.app

            self.env.sim.render()
            omni.kit.app.get_app().update()
        if self.capture == "kit":
            self.vis.set_camera_view(self.eye, self.look)
            if args.renderer_camera:
                from isaaclab_physx.renderers.kit_viewport_utils import set_kit_renderer_camera_view

                set_kit_renderer_camera_view(eye=self.eye, target=self.look, camera_prim_path=self.cam_path)
            rgb = np.asarray(self.vis.render_rgb_array())[..., :3]
            if self.seg is None and getattr(self.vis, "_rgb_render_product", None) is not None:
                import omni.replicator.core as rep

                self.seg = rep.AnnotatorRegistry.get_annotator("instance_id_segmentation_fast", init_params={"colorize": False},
                                                              device="cpu")
                self.seg.attach([self.vis._rgb_render_product])
                log(f"segmentation attached to {self.vis._rgb_render_product.path}; partitions {self._partitions()}")
                return rgb, None, None
            d = self.seg.get_data() if self.seg is not None else None
            if not d:
                return rgb, None, None
            data = np.asarray(d.get("data") if isinstance(d, dict) else d)
            labels = (d.get("info") or {}).get("idToLabels") if isinstance(d, dict) else None
            return rgb, (data.reshape(H, W) if data.size == H * W else None), labels
        if self.capture == "newton_gl":
            self.vis.set_camera_view(self.eye, self.look)
            with_step = getattr(self.vis, "step", None)
            if with_step is not None:
                with_step(0.0)
            return np.asarray(self.vis.render_rgb_array())[..., :3], None, None
        out = self.cam.data.output
        rgb = out["rgb"][0].detach().cpu().numpy()[..., :3].astype(np.uint8)
        seg = out["instance_id_segmentation_fast"][0].detach().cpu().numpy().reshape(H, W)
        info = self.cam.data.info
        info0 = info[0] if isinstance(info, (list, tuple)) else info
        labels = ((info0 or {}).get("instance_id_segmentation_fast") or {}).get("idToLabels")
        return rgb, seg, labels

    def frame(self) -> np.ndarray:
        t0 = time.time()
        rgb, seg, labels = self._render()
        p = self.robot.data.root_pos_w[0].detach().cpu().tolist()
        row = {"i": self.i, "phys": [round(x, 4) for x in p], "fabric_body": self._fabric_t(self.body),
               "fabric_mesh": self._fabric_t(self.mesh), "usd_body": self._usd_t(self.body), "proj": self.project(p),
               "px": None, "cx": None, "cy": None, "rgb_mean": float(rgb.mean())}
        if seg is not None and labels:
            ids = [int(k) for k, v in labels.items() if self.root in str(v) or "/Robot" in str(v)]
            mask = np.isin(seg, ids) if ids else np.zeros(seg.shape, bool)
            row["px"] = int(mask.sum())
            if row["px"]:
                ys, xs = np.nonzero(mask)
                row["cx"], row["cy"] = float(xs.mean()), float(ys.mean())
            if self.top_labels is None or self.i == WARMUP_FRAMES + 1:
                u, c = np.unique(seg, return_counts=True)
                order = np.argsort(-c)[:10]
                self.top_labels = [[str(labels.get(str(int(u[k])), u[k])), int(c[k])] for k in order]
                log(f"frame {self.i} top labels {self.top_labels}")
        row["ms"] = round(1000 * (time.time() - t0), 1)
        self.rows.append(row)
        self.frames_f.write(json.dumps(row) + "\n")
        self.frames_f.flush()
        self.small.append(rgb[::4, ::4].copy())
        if self.capture != "kit":
            if self.writer is None:
                from fauna_lab.envs.video import Mp4Writer

                self.writer = Mp4Writer(OUT / "clip.mp4", rgb.shape[1], rgb.shape[0], 50)
            self.writer.write(np.ascontiguousarray(rgb))
        if self.i % 50 == 0:
            log(f"frame {self.i} phys {row['phys']} fabric_body {row['fabric_body']} usd_body {row['usd_body']} px {row['px']} "
                f"c=({row['cx']},{row['cy']}) proj {row['proj']}")
        self.i += 1
        return rgb

    # -- the end ----------------------------------------------------------------------------------------------------------
    def finish(self, extra: dict) -> dict:
        if self.writer is not None:
            self.writer.close()
        self.frames_f.close()
        res = {"capture": self.capture, "argv": sys.argv[1:], "device": CFG["inference"]["device"],
               "disable_fabric": CFG["inference"].get("disable_fabric"), "frames": len(self.rows), "robot": self.root,
               "body": self.body, "mesh": self.mesh, "eye": self.eye, "look": self.look, "top_labels": self.top_labels,
               "partitions": self._partitions(), "camera_usd": self._usd_t(self.cam_path),
               "camera_intrinsics": self._intrinsics(), **extra, **verdict(self.rows)}
        (OUT / "result.json").write_text(json.dumps(res, indent=1, default=str))
        contact_sheet(self.small, self.rows, OUT / "contact.png")
        log("result " + json.dumps({k: res[k] for k in ("verdict", "moved_m", "fabric_body_moved_m", "fabric_mesh_moved_m",
                                                         "usd_body_moved_m", "visible", "centroid_px", "expected_px",
                                                         "track_err_px")}, default=str))
        return res


def contact_sheet(small: list[np.ndarray], rows: list[dict], path: Path) -> None:
    """Six frames, 2x3, with the projected root (red cross) and the drawn robot's centroid (green cross)."""
    if not small:
        return
    from PIL import Image, ImageDraw

    n = len(small)
    picks = sorted({min(n - 1, WARMUP_FRAMES + k * max(1, (n - 1 - WARMUP_FRAMES) // 5)) for k in range(6)})
    h, w = small[0].shape[:2]
    sheet = Image.new("RGB", (3 * w, 2 * h))
    for j, k in enumerate(picks[:6]):
        im = Image.fromarray(small[k])
        d = ImageDraw.Draw(im)
        r = rows[k]
        for pt, col in ((r.get("proj"), (255, 0, 0)), ((r["cx"], r["cy"]) if r.get("cx") is not None else None, (0, 255, 0))):
            if pt:
                x, y = pt[0] / 4, pt[1] / 4
                d.line([(x - 8, y), (x + 8, y)], fill=col, width=2)
                d.line([(x, y - 8), (x, y + 8)], fill=col, width=2)
        d.text((4, 4), f"#{k} px={r.get('px')}", fill=(255, 255, 0))
        sheet.paste(im, ((j % 3) * w, (j // 3) * h))
    sheet.save(path)


def main() -> None:
    dump_settings("start")
    t0 = time.time()
    launcher = _Launcher(CFG, checkpoint_path=args.load_model)
    env = launcher._env.unwrapped
    if args.rtx_sensors:
        env.sim.set_setting("/isaaclab/render/rtx_sensors", True)
        env.has_rtx_sensors = True
    probe = Probe(env, args.capture)
    recorders = []
    if args.capture == "kit":                    # fauna-lab's ClipRecorder calls our frame function once per env step
        cur = launcher._env
        while cur is not None:
            rec = getattr(cur, "recorder", None)
            if rec is not None and hasattr(rec, "_frame_source"):
                rec._frame_source = probe.frame
                recorders.append(rec)
            cur = getattr(cur, "env", None)
        if not recorders:
            raise RuntimeError("no fauna-lab ClipRecorder around the env (is inference_video enabled in the config?)")
    log(f"env ready in {time.time() - t0:.0f}s; device {env.device}")
    dump_settings("env")
    mult = launcher.decimation_multiplier
    term = env.command_manager.get_term("base_velocity")
    command = term.vel_command_b if hasattr(term, "vel_command_b") else term.current_command
    outputs = None
    step = 0
    t1 = time.time()
    while simulation_app.is_running() and step < args.steps * mult:
        if step % mult == 0:
            command[:] = torch.tensor(fauna_common.demo_command(step // mult), device=command.device, dtype=command.dtype)
            with torch.inference_mode():
                outputs = launcher.run_inference(launcher.get_measurements())
        launcher.step(outputs)
        if args.capture != "kit":
            probe.frame()
        launcher.reset_carry_on_done()
        step += 1
    for rec in recorders:
        rec.close()
    probe.finish({"wall_s": round(time.time() - t1, 1), "setup_s": round(t1 - t0, 1), "mult": mult})
    clips = sorted(Path(OUT / "kit_clip").glob("*.mp4"))
    if clips:
        clips[0].rename(OUT / "clip.mp4")
    launcher.terminate()


if __name__ == "__main__":
    import inspect

    from _app import run

    # fauna-lab c2457d8 changed run(main, simulation_app) to run(main); the probe runs on images of either pin
    run(main) if len(inspect.signature(run).parameters) == 1 else run(main, simulation_app)
