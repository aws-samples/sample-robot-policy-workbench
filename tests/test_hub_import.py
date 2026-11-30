"""Hugging Face dataset import (design §5.8, imported datasets): resolve, download + verify, v2.1 -> v3.0, checks.

Offline: a fake Hub serves a synthetic LeRobot v2.1 (and v3.0) dataset from a local directory. Needs ffmpeg for the
test videos. Set LEROBOT_PYTHON to an interpreter with lerobot (>= 0.4) to also load the converted dataset.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "contracts"), str(ROOT / "images" / "dataset")]

from robots_sim_contracts.hub import HubError, dataset_files, licence_of, parse_repo, robot_fit  # noqa: E402

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is needed for the test videos")

FPS = 30
NAMES = ["shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos", "wrist_flex.pos", "wrist_roll.pos", "gripper.pos"]
SO101 = {"robot_type": "so101_follower", "fps": 30, "state": NAMES, "action": NAMES,
         "cameras": ["observation.images.front", "observation.images.wrist"], "needs_record_dataset": True}
COMMIT = "a" * 40


def jpeg(i: int, w: int = 64, h: int = 48) -> bytes:
    """A frame with its index drawn as 8 bit blocks (decodable after compression)."""
    from PIL import Image

    a = np.zeros((h, w, 3), np.uint8)
    for b in range(8):
        if (i >> b) & 1:
            a[0:16, b * 8 + 2:b * 8 + 6] = 255
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, "JPEG", quality=95)
    return buf.getvalue()


def make_v21(root: Path, lengths=(40, 25), cams=("front", "wrist")) -> Path:
    from robots_sim_dataset.lerobot_v3 import encode_jpegs

    feats = {"action": {"dtype": "float32", "shape": [6], "names": NAMES},
             "observation.state": {"dtype": "float32", "shape": [6], "names": NAMES}}
    vinfo = {"video.height": 48, "video.width": 64, "video.codec": "h264", "video.pix_fmt": "yuv420p",
             "video.is_depth_map": False, "video.fps": FPS, "video.channels": 3, "has_audio": False}
    for c in cams:
        feats[f"observation.images.{c}"] = {"dtype": "video", "shape": [48, 64, 3], "names": ["height", "width", "channels"],
                                            "video_info": vinfo, "info": vinfo}
    for k in ("timestamp",):
        feats[k] = {"dtype": "float32", "shape": [1], "names": None}
    for k in ("frame_index", "episode_index", "index", "task_index"):
        feats[k] = {"dtype": "int64", "shape": [1], "names": None}
    meta = root / "meta"
    meta.mkdir(parents=True)
    info = {"codebase_version": "v2.1", "robot_type": "so101_follower", "total_episodes": len(lengths),
            "total_frames": sum(lengths), "total_tasks": 1, "total_videos": len(lengths) * len(cams), "total_chunks": 1,
            "chunks_size": 1000, "fps": FPS, "splits": {"train": f"0:{len(lengths)}"},
            "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
            "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4", "features": feats}
    (meta / "info.json").write_text(json.dumps(info, indent=2))
    (meta / "tasks.jsonl").write_text(json.dumps({"task_index": 0, "task": "Grab orange and place into plate"}) + "\n")
    eps, stats, frame = [], [], 0
    for e, n in enumerate(lengths):
        state = (np.arange(n * 6, dtype=np.float32).reshape(n, 6) + 1000 * e)
        action = state + 0.5
        cols = {"action": action, "observation.state": state, "timestamp": (np.arange(n) / FPS).astype(np.float32),
                "frame_index": np.arange(n), "episode_index": np.full(n, e), "index": np.arange(frame, frame + n),
                "task_index": np.zeros(n, np.int64)}
        arrays = [pa.FixedSizeListArray.from_arrays(pa.array(cols[k].reshape(-1), pa.float32()), 6)
                  if k in ("action", "observation.state") else pa.array(cols[k]) for k in cols]
        p = root / f"data/chunk-000/episode_{e:06d}.parquet"
        p.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_arrays(arrays, names=list(cols)), p)
        st = {k: {"min": cols[k].min(0).tolist(), "max": cols[k].max(0).tolist(), "mean": cols[k].mean(0).tolist(),
                  "std": cols[k].std(0).tolist(), "count": [n]} for k in ("action", "observation.state")}
        for c in cams:
            v = root / f"videos/chunk-000/observation.images.{c}/episode_{e:06d}.mp4"
            v.parent.mkdir(parents=True, exist_ok=True)
            encode_jpegs([jpeg(i) for i in range(n)], v, FPS, "h264")
            st[f"observation.images.{c}"] = {"min": [[[0.0]]] * 3, "max": [[[1.0]]] * 3, "mean": [[[0.1 * (e + 1)]]] * 3,
                                             "std": [[[0.2]]] * 3, "count": [10]}
        eps.append({"episode_index": e, "tasks": ["Grab orange and place into plate"], "length": n})
        stats.append({"episode_index": e, "stats": st})
        frame += n
    (meta / "episodes.jsonl").write_text("".join(json.dumps(x) + "\n" for x in eps))
    (meta / "episodes_stats.jsonl").write_text("".join(json.dumps(x) + "\n" for x in stats))
    (root / "README.md").write_text("---\nlicense: apache-2.0\n---\n# test dataset\n")
    (root / ".gitattributes").write_text("*.mp4 filter=lfs\n")
    return root


def git_blob(b: bytes) -> str:
    return hashlib.sha1(f"blob {len(b)}\0".encode() + b).hexdigest()  # noqa: S324


class FakeHub:
    """Serves a local directory as ``repo@COMMIT``: LFS (sha256) for media and parquet, git blobs for the rest."""

    def __init__(self, root: Path, *, gated=False, licence="apache-2.0") -> None:
        self.root, self.gated, self.licence = root, gated, licence
        self.fetched: list[str] = []

    def dataset_info(self, repo, revision):
        if self.gated:
            raise HubError(f"{repo} is private or gated on the Hugging Face Hub: only public datasets can be imported yet")
        sib = []
        for p in sorted(self.root.rglob("*")):
            if p.is_file():
                b = p.read_bytes()
                s = {"rfilename": p.relative_to(self.root).as_posix(), "size": len(b), "blobId": git_blob(b)}
                if p.suffix in (".mp4", ".parquet"):
                    s["lfs"] = {"sha256": hashlib.sha256(b).hexdigest(), "size": len(b)}
                sib.append(s)
        return {"sha": COMMIT, "gated": False, "private": False, "siblings": sib, "cardData": {"license": self.licence}}

    def read_file(self, repo, commit, path):
        return (self.root / path).read_bytes()

    def fetch(self, url, dest):
        rel = url.split(f"/resolve/{COMMIT}/", 1)[1]
        self.fetched.append(rel)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(self.root / rel, dest)


def do_import(src: Path, out: Path, **kw):
    from robots_sim_dataset.hub_import import import_dataset

    hub = FakeHub(src)
    return import_dataset("owner/ds", "main", out, client=hub, fetch=hub.fetch, **kw), hub


# ----------------------------------------------------------------------------- the shared Hub helpers


def test_parse_repo_accepts_ids_and_urls():
    assert parse_repo("LightwheelAI/leisaac-pick-orange") == ("LightwheelAI/leisaac-pick-orange", "main")
    assert parse_repo("https://huggingface.co/datasets/lerobot/svla_so101_pickplace") == ("lerobot/svla_so101_pickplace", "main")
    assert parse_repo("https://huggingface.co/datasets/a/b/tree/v1.0", None) == ("a/b", "v1.0")
    assert parse_repo("a/b", "0123abc") == ("a/b", "0123abc")
    for bad in ("", "noslash", "a/b/c", "../etc", "a/..", "https://example.com/datasets/a/b"):
        with pytest.raises(HubError):
            parse_repo(bad)
    with pytest.raises(HubError):
        parse_repo("a/b", "../main")


def test_dataset_files_keep_the_dataset_and_its_card_only():
    info = {"siblings": [{"rfilename": n, "size": 1, "blobId": "x"} for n in
                         ("meta/info.json", "data/chunk-000/file-000.parquet", "README.md", ".gitattributes",
                          "scripts/make.py", "videos/k/chunk-000/file-000.mp4", "meta/../../x")]}
    assert [f["path"] for f in dataset_files(info)] == ["README.md", "data/chunk-000/file-000.parquet", "meta/info.json",
                                                        "videos/k/chunk-000/file-000.mp4"]
    assert licence_of({"cardData": {"license": ["mit", "cc-by-4.0"]}}) == "mit, cc-by-4.0"
    assert licence_of({"tags": ["license:apache-2.0"]}) == "apache-2.0"


def test_robot_fit_names_what_differs():
    feats = {"observation.state": {"names": NAMES, "shape": [6]}, "action": {"names": NAMES, "shape": [6]},
             "observation.images.front": {"dtype": "video"}, "observation.images.wrist": {"dtype": "video"}}
    assert robot_fit(feats, SO101) == []
    other = {**feats, "observation.images.up": {"dtype": "video"}}
    del other["observation.images.front"]
    assert "cameras" in robot_fit(other, SO101)[0]
    assert any("observation.state" in w for w in robot_fit({**feats, "observation.state": {"names": ["a"]}}, SO101))
    assert robot_fit(feats, None)


# ----------------------------------------------------------------------------- import


def test_v21_is_mirrored_and_converted_to_v3(tmp_path):
    src = make_v21(tmp_path / "hub")
    summary, hub = do_import(src, tmp_path / "out")
    out = tmp_path / "out"
    assert ".gitattributes" not in hub.fetched and "README.md" in hub.fetched
    assert summary["originalFormat"] == "v2.1" and summary["converted"] and summary["commit"] == COMMIT
    assert summary["episodes"] == 2 and summary["frames"] == 65 and summary["licence"] == "apache-2.0"
    assert summary["taskNames"] == ["Grab orange and place into plate"] and summary["warnings"] == []
    assert robot_fit({c["key"]: {"dtype": "video"} for c in summary["cameras"]}
                     | {"observation.state": {"names": summary["state"]}, "action": {"names": summary["action"]}}, SO101) == []
    info = json.loads((out / "meta/info.json").read_text())
    assert info["codebase_version"] == "v3.0" and info["data_path"].startswith("data/chunk-{chunk_index")
    assert "total_chunks" not in info and "video_info" not in info["features"]["observation.images.front"]
    # one file per episode, data and videos byte-identical to the source
    for e in (0, 1):
        assert (out / f"data/chunk-000/file-{e:03d}.parquet").read_bytes() == \
            (src / f"data/chunk-000/episode_{e:06d}.parquet").read_bytes()
        assert (out / f"videos/observation.images.wrist/chunk-000/file-{e:03d}.mp4").read_bytes() == \
            (src / f"videos/chunk-000/observation.images.wrist/episode_{e:06d}.mp4").read_bytes()
    assert not (out / "videos/chunk-000").exists() and not (out / "data/chunk-000/episode_000000.parquet").exists()
    assert not any((out / "meta").glob("*.jsonl"))
    eps = pq.read_table(out / "meta/episodes/chunk-000/file-000.parquet").to_pylist()
    assert [(r["dataset_from_index"], r["dataset_to_index"], r["data/file_index"]) for r in eps] == [(0, 40, 0), (40, 65, 1)]
    assert eps[1]["videos/observation.images.front/to_timestamp"] == pytest.approx(25 / FPS)
    assert eps[1]["videos/observation.images.front/from_timestamp"] == 0.0 and eps[0]["stats/action/count"] == [40]
    stats = json.loads((out / "meta/stats.json").read_text())
    state = np.concatenate([np.arange(n * 6).reshape(n, 6) + 1000 * e for e, n in enumerate((40, 25))])
    assert stats["observation.state"]["mean"] == pytest.approx(state.mean(0).tolist())
    assert stats["observation.state"]["q50"] == pytest.approx(np.quantile(state, 0.5, axis=0).tolist())
    assert np.asarray(stats["observation.images.front"]["mean"]) == pytest.approx(np.full((3, 1, 1), 0.15))
    assert stats["observation.images.front"]["count"] == [20]
    origin = json.loads((out / "meta/robots_sim.json").read_text())
    assert origin["source"] == {"hub": "owner/ds", "revision": "main", "commit": COMMIT, "licence": "apache-2.0",
                                "url": f"https://huggingface.co/datasets/owner/ds/tree/{COMMIT}"}


def test_v3_is_mirrored_as_is(tmp_path):
    first = make_v21(tmp_path / "v21")
    do_import(first, tmp_path / "v3")                    # a v3.0 tree to serve
    (tmp_path / "v3/meta/robots_sim.json").unlink()
    before = {p.relative_to(tmp_path / "v3").as_posix(): p.read_bytes() for p in (tmp_path / "v3").rglob("*") if p.is_file()}
    summary, _ = do_import(tmp_path / "v3", tmp_path / "mirror")
    assert summary["originalFormat"] == "v3.0" and not summary["converted"] and summary["frames"] == 65
    after = {p.relative_to(tmp_path / "mirror").as_posix(): p.read_bytes()
             for p in (tmp_path / "mirror").rglob("*") if p.is_file() and p.name != "robots_sim.json"}
    assert after == before


def test_a_file_that_does_not_verify_fails_the_import(tmp_path):
    from robots_sim_dataset.hub_import import ImportFailed, import_dataset

    src = make_v21(tmp_path / "hub")
    hub = FakeHub(src)
    info = hub.dataset_info("owner/ds", "main")

    def tampered(url, dest):
        hub.fetch(url, dest)
        if dest.suffix == ".mp4":
            dest.write_bytes(dest.read_bytes()[:-1] + b"\0")
    hub.dataset_info = lambda *_: info
    with pytest.raises(ImportFailed, match="sha256"):
        import_dataset("owner/ds", "main", tmp_path / "out", client=hub, fetch=tampered)


def test_size_limit_layout_errors_and_short_videos(tmp_path):
    from robots_sim_dataset.hub_import import ImportFailed

    src = make_v21(tmp_path / "hub")
    with pytest.raises(ImportFailed, match="at most"):
        do_import(src, tmp_path / "big", max_bytes=1000)
    # an episode whose rows disagree with meta/episodes.jsonl
    bad = make_v21(tmp_path / "bad")
    eps = (bad / "meta/episodes.jsonl").read_text().replace('"length": 25', '"length": 26')
    (bad / "meta/episodes.jsonl").write_text(eps)
    with pytest.raises(ImportFailed, match="26"):
        do_import(bad, tmp_path / "out-bad")
    # a video shorter than its episode is reported (LeRobot would fail on the missing frames at training time)
    short = make_v21(tmp_path / "short")
    from robots_sim_dataset.lerobot_v3 import encode_jpegs

    encode_jpegs([jpeg(i) for i in range(20)], short / "videos/chunk-000/observation.images.front/episode_000001.mp4",
                 FPS, "h264")
    summary, _ = do_import(short, tmp_path / "out-short")
    assert summary["warnings"] and "20 frames" in summary["warnings"][0]


def test_job_imports_uploads_and_reports(tmp_path, monkeypatch):
    from robots_sim_dataset import hub_import, job

    src = make_v21(tmp_path / "hub")
    hub = FakeHub(src)
    monkeypatch.setattr(hub_import, "HubClient", lambda *a, **k: hub)
    monkeypatch.setattr(hub_import, "_fetch", lambda url, dest, _t: hub.fetch(url, dest))
    uploaded = tmp_path / "s3"

    def upload(_bucket, local, prefix):
        shutil.copytree(local, uploaded / prefix)
        return sum(1 for p in Path(local).rglob("*") if p.is_file())

    monkeypatch.setattr(job, "source_upload", upload)

    class Item:
        def __init__(self):
            self.item = {"origin": "huggingface", "name": "ds", "status": "queued",
                         "source": {"hub": "owner/ds", "revision": "main", "commit": COMMIT}}
            self.updates = []

        def get(self):
            return dict(self.item)

        def update(self, **attrs):
            self.updates.append(attrs)
            self.item.update(attrs)

    item = Item()
    monkeypatch.setattr(job, "DatasetItem", lambda _t, _d: item)
    assert job.run_job("d1", "bucket", "table") == 0
    assert item.item["status"] == "succeeded" and item.item["datasetPrefix"] == "datasets/d1/dataset/"
    assert item.item["summary"]["episodes"] == 2 and item.item["tasks"] == ["Grab orange and place into plate"]
    assert (uploaded / "datasets/d1/dataset/meta/info.json").exists() and "archiveKey" not in item.item
    assert "downloading" in {u.get("phase") for u in item.updates}
    # a failure (here: the Hub refuses) ends as a reported, terminal state
    hub.gated = True
    item.item.update(status="queued")
    assert job.run_job("d2", "bucket", "table") == 1
    assert item.item["status"] == "failed" and "gated" in item.item["failureReason"]


@pytest.mark.skipif(not os.environ.get("LEROBOT_PYTHON"), reason="set LEROBOT_PYTHON to a Python with lerobot>=0.4")
def test_lerobot_loads_the_converted_dataset(tmp_path):
    src = make_v21(tmp_path / "hub")
    do_import(src, tmp_path / "out")
    script = textwrap.dedent(f"""
        import json, torch
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
        ds = LeRobotDataset("local/imported", root={str(tmp_path / 'out')!r}, video_backend="pyav")
        def frame_no(img):
            a = img.numpy().mean(0)
            return sum(1 << b for b in range(8) if a[0:16, b * 8 + 2:b * 8 + 6].mean() > 0.5)
        frames = [frame_no(ds[i]["observation.images.wrist"]) for i in (0, 39, 40, 52, 64)]
        sub = LeRobotDataset("local/imported", root={str(tmp_path / 'out')!r}, episodes=[1], video_backend="pyav",
                             delta_timestamps={{"action": [t / 30 for t in range(10)]}})
        print(json.dumps({{"len": len(ds), "frames": frames, "state": ds[40]["observation.state"].tolist(),
                          "sub": len(sub), "chunk": list(sub[0]["action"].shape), "task": ds[0]["task"]}}))
    """)
    r = subprocess.run([os.environ["LEROBOT_PYTHON"], "-c", script], capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-3000:]
    got = json.loads(r.stdout.strip().splitlines()[-1])
    assert got["len"] == 65 and got["frames"] == [0, 39, 0, 12, 24] and got["sub"] == 25 and got["chunk"] == [10, 6]
    assert got["state"] == pytest.approx([1000.0 + i for i in range(6)]) and got["task"] == "Grab orange and place into plate"
