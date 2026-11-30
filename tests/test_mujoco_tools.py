"""What a search over PickOrange in MuJoCo needs from the engine: shorter episodes that stop when nothing moves,
rollout videos, visual randomisation, and demonstrations that carry labels other than what was executed (DART, DAgger)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ROOT / "packages"
for p in ("contracts", "images/control", "examples/components/pick_place_expert"):
    sys.path.insert(0, str(ROOT / p))

pytest.importorskip("strands_robots")
pytest.importorskip("mujoco")

from robots_sim_contracts.instances import make_instances  # noqa: E402
from robots_sim_contracts.mujoco_arm import pads_dir  # noqa: E402
from robots_sim_contracts.mujoco_world import World, run_episode  # noqa: E402
from robots_sim_contracts.packages import load_robot, load_scene, load_task  # noqa: E402

ROBOT = load_robot("so101", PACKAGES)
if pads_dir(ROBOT.doc, PACKAGES) is None:
    pytest.skip("the SO-101's jaw pads are not fetched (scripts/fetch_assets.py)", allow_module_level=True)
SCENE, TASK = load_scene("leisaac_kitchen_orange", PACKAGES), load_task("pick_orange", PACKAGES)


def inst(index=0, **over):
    return {**make_instances(TASK, SCENE, seed=42, count=index + 1)[index], **over}


def episode(make, i=None, **kw):
    return run_episode(i or inst(), ROBOT.doc, TASK.doc, make, scene_doc=SCENE.doc, scene_dir=SCENE.dir,
                       packages=PACKAGES, **kw)


class Hold:
    """A policy that keeps commanding the pose it started in: what a stuck VLA looks like."""
    units, hz = "rad", 30.0
    q0 = None

    def act(self, obs, *, instruction=None):
        if self.q0 is None:
            self.q0 = np.asarray(obs.joints.positions, dtype=float).copy()
        return self.q0


def test_an_episode_nothing_moves_in_ends_early_and_says_so():
    from strands_robots import Policy

    class Still(Hold, Policy):
        pass

    long = inst(timeout_s=60.0)
    v = episode(lambda instruction: Still(), long, stall_s=4.0)
    assert not v["success"] and v["endReason"] == "stalled" and v["episodeSimS"] < 12
    assert v["failureReason"].startswith("stalled: nothing moved for 4 s") and v["itemsInContainer"] == 0
    # without the stop, the same episode runs to its timeout
    short = inst(timeout_s=8.0)
    v = episode(lambda instruction: Still(), short)
    assert v["endReason"] == "timeout" and v["episodeSimS"] >= 8


def test_the_expert_is_not_stopped_while_it_works():
    from pick_place_expert.policy import make_policy

    params = {"open_deg": 70.0}
    v = episode(lambda instruction, world=None: make_policy({}, params, instruction, world=world), inst(1), stall_s=6.0)
    assert v["success"], v


def test_dart_executes_noise_and_labels_the_clean_plan():
    from pick_place_expert.policy import make_policy

    seen = []

    def tap(world, obs, action):
        seen.append((np.asarray(action, dtype=float), None if world.label is None else np.asarray(world.label)))
    params = {"noise_deg": 2.0, "noise_hold_s": 0.4, "seed": 3}
    v = episode(lambda instruction, world=None: make_policy({}, params, instruction, world=world),
                inst(timeout_s=20.0), on_step=tap)
    assert len(seen) > 300
    diff = np.array([a - l for a, l in seen])
    assert (np.abs(diff[:, 5]) < 1e-9).all()                              # the gripper is never perturbed
    assert (np.abs(diff[:, :5]).max(axis=1) < 1e-12).sum() > 20           # the grasp and release run the clean plan
    spread = np.degrees(diff[:, :5].std())
    assert 1.0 < spread < 3.0                                              # the noise executed: about 2 degrees
    assert v["engine"] == "mujoco"
    # the label is the plan, whatever noise was executed: the first second of it (before the plan reads the arm's
    # sag) is the same as a noise-free run's
    labels = np.array([l for _, l in seen])
    clean = []
    episode(lambda instruction, world=None: make_policy({}, {}, instruction, world=world), inst(timeout_s=20.0),
            on_step=lambda w, o, a: clean.append(np.asarray(w.label)))
    assert np.allclose(labels[:40], np.array(clean)[:40], atol=1e-9)
    # without noise the label equals what was executed
    plain = []
    episode(lambda instruction, world=None: make_policy({}, {}, instruction, world=world), inst(timeout_s=5.0),
            on_step=lambda w, o, a: plain.append(np.abs(np.asarray(a) - np.asarray(w.label)).max()))
    assert max(plain) < 1e-12


def test_a_learner_drives_and_the_expert_labels_the_states_it_visits():
    """DAgger: with beta 0 the learner's actions are executed; the label is the expert's action from the measured state."""
    from pick_place_expert.policy import PickPlaceExpert

    class Learner:
        """Drifts the shoulder pan: a learner that goes the wrong way."""
        calls = 0

        def reset(self):
            pass

        def needs_observation(self, *, instruction=None):
            return False

        def act(self, obs, *, instruction=None):
            Learner.calls += 1
            q = np.asarray(obs.joints.positions, dtype=float).copy()
            q[0] += 0.002
            return q

    rows = []
    v = episode(lambda instruction, world=None: PickPlaceExpert(world, {"beta": 0.0, "segment_s": 1.0}, learner=Learner()),
                inst(timeout_s=15.0),
                on_step=lambda w, o, a: rows.append((np.asarray(a), np.asarray(w.label), np.asarray(o.joints.positions))))
    assert Learner.calls > 300 and not v["success"]
    acts, labels, state = (np.array(x) for x in zip(*rows))
    assert np.degrees(np.abs(acts[:, 0] - state[:, 0]).max()) < 1.0       # the learner's tiny drifts are what was executed
    assert np.degrees(np.abs(labels - acts).max()) > 5.0                  # while the expert's label asks for far more
    assert np.degrees(labels[:, 1].max() - labels[:, 1].min()) > 10.0      # and the label moves on: it works from the state


def test_visual_randomisation_is_seeded_and_changes_what_the_cameras_see():
    world = [World(inst(), ROBOT.doc, SCENE.doc, SCENE.dir, PACKAGES) for _ in range(3)]
    try:
        for w in world:
            w.add_cameras(["front"])
        for w in world:
            w.sim.render("front")                                          # the first render also settles the scene
        base = np.asarray(world[0].sim.render("front")).astype(int)
        world[0].randomise_visuals(0.0, 1)                                 # level 0: nothing
        assert (np.asarray(world[0].sim.render("front")).astype(int) == base).all()
        a = world[1].randomise_visuals(1.0, 7)
        b = world[2].randomise_visuals(1.0, 7)
        assert a == b and a["level"] == 1.0
        ia, ib = (np.asarray(w.sim.render("front")).astype(int) for w in world[1:])
        assert (ia == ib).all()                                            # the same seed gives the same picture
        assert np.abs(ia - base).mean() > 1.0                              # and it is a different one
    finally:
        for w in world:
            w.close()


def test_a_rollout_video_is_written_for_an_episode():
    pytest.importorskip("av")
    from pick_place_expert.policy import make_policy
    from robots_sim_control.mujoco_record import Tee, VideoTap

    video = VideoTap(fps=5.0, height=120)
    v = episode(lambda instruction, world=None: make_policy({}, {}, instruction, world=world), inst(timeout_s=6.0),
                on_step=Tee(None, video))
    assert v["engine"] == "mujoco" and 25 <= len(video) <= 35                  # 6 s at 5 frames per second
    import tempfile

    with tempfile.TemporaryDirectory() as d:
        out = video.save(Path(d) / "camera.mp4")
        assert out and out.stat().st_size > 5_000
        import av

        with av.open(str(out)) as c:
            s = c.streams.video[0]
            assert s.frames in (0, len(video)) or abs(s.frames - len(video)) <= 1
            assert s.height == 120 and s.width % 2 == 0


def test_the_one_orange_task_is_a_third_of_pick_orange():
    """The curriculum step: one orange and the plate, the same scorer; the expert finishes it in about 15 s."""
    from pick_place_expert.policy import make_policy

    one = load_task("pick_one_orange", PACKAGES)
    i = make_instances(one, SCENE, seed=42, count=2)[1]
    assert [o["name"] for o in i["objects"]] == ["Orange001", "Plate"] and i["timeout_s"] == 60
    v = run_episode(i, ROBOT.doc, one.doc, lambda instruction, world=None: make_policy({}, {}, instruction, world=world),
                    scene_doc=SCENE.doc, scene_dir=SCENE.dir, packages=PACKAGES)
    assert v["success"] and v["itemsTotal"] == 1 and v["itemsInContainer"] == 1 and v["endedAtRest"], v
    assert v["durationS"] < 30


def test_items_stats_accepts_decimals_from_dynamodb():
    from decimal import Decimal
    from robots_sim_contracts.stats import aggregate, paired_items
    v = [{"success": False, "itemsInContainer": Decimal(i), "itemsTotal": Decimal(3), "itemsEverInContainer": ["a"]} for i in (0, 1, 2)]
    m = aggregate(v)
    assert m["itemsPlacedMean"] == 1.0 and m["itemsTotal"] == 3
    assert paired_items(dict(enumerate(v)), dict(enumerate(v)), [0, 1, 2])["meanDiff"] == 0.0
