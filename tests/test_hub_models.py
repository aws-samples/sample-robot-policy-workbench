"""Models imported from the Hugging Face Hub (POST /v1/models): validation, the catalog, runs, the mirror job."""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
from fixture_packages import TREE  # noqa: E402
os.environ["PACKAGES_DIR"] = str(TREE)
sys.path.insert(0, str(ROOT / "images" / "dataset"))

from robots_sim_api import catalog  # noqa: E402
from robots_sim_api.app import build_app  # noqa: E402
from robots_sim_api.runs import ArtifactStore, InMemoryRunStore  # noqa: E402
from robots_sim_contracts.hub import HubError  # noqa: E402
from robots_sim_contracts.hub_model import MODEL_ITEM, MODEL_KEY_PREFIX, git_blob_id  # noqa: E402

from test_api import FakeDatasetLauncher, FakeLauncher, call  # noqa: E402

CONFIG = {"type": "smolvla", "n_action_steps": 50,
          "input_features": {"observation.state": {"type": "STATE", "shape": [6]},
                             "observation.images.front": {"type": "VISUAL", "shape": [3, 480, 640]},
                             "observation.images.wrist": {"type": "VISUAL", "shape": [3, 480, 640]}},
          "output_features": {"action": {"type": "ACTION", "shape": [6]}}}
SHA = "c" * 40


class ModelHub:
    def __init__(self, config=CONFIG, *, gated=False, weights=900_000_000, files=None):
        self.config, self.gated, self.weights = json.dumps(config).encode(), gated, weights
        self.files = files

    def model_info(self, repo, revision):
        if repo == "nobody/nothing":
            raise HubError("not found on the Hugging Face Hub", 404)
        if self.gated:
            raise HubError(f"{repo} is private or gated on the Hugging Face Hub: only public models can be imported")
        sib = self.files if self.files is not None else [
            {"rfilename": "config.json", "size": len(self.config), "blobId": git_blob_id(self.config)},
            {"rfilename": "model.safetensors", "size": self.weights, "lfs": {"sha256": "f" * 64, "size": self.weights}},
            {"rfilename": "train_config.json", "size": 10, "blobId": "x"},
            {"rfilename": "README.md", "size": 10, "blobId": "y"}]
        return {"sha": SHA, "cardData": {"license": "apache-2.0", "datasets": ["LightwheelAI/leisaac-pick-orange"]},
                "siblings": sib}

    def read_model_file(self, repo, commit, path):
        assert path == "config.json" and commit == SHA
        return self.config


class Artifacts(ArtifactStore):
    def __init__(self):
        super().__init__(None)
        self.deleted = []

    def delete_prefix(self, prefix):
        self.deleted.append(prefix)
        return 3


def env(hub=None):
    catalog._CACHE.update(at=0.0, data=None)
    store, dsl, art, launcher = InMemoryRunStore(), FakeDatasetLauncher(), Artifacts(), FakeLauncher()
    return build_app(store, launcher, art, dataset_launcher=dsl, hub=hub or ModelHub()), store, dsl, art, launcher


def test_a_hub_checkpoint_is_imported_and_runs_once_mirrored():
    app, store, dsl, art, launcher = env()
    code, m = call(app, "POST", "/v1/models", {"hub": "https://huggingface.co/wsagi/SmolVLA-PickOrange/tree/ckpt-30k",
                                               "robot": "so101", "task": "pick_orange", "name": "smolvla_orange_30k"})
    assert code == 202, m
    assert m["status"] == "queued" and m["packagePrefix"] == "models/hub/smolvla_orange_30k" and m["files"] == 2
    assert m["source"] == {"hub": "wsagi/SmolVLA-PickOrange", "revision": "ckpt-30k", "commit": SHA,
                           "url": f"https://huggingface.co/wsagi/SmolVLA-PickOrange/tree/{SHA}", "licence": "apache-2.0"}
    doc = m["model"]
    assert doc["policy_type"] == "smolvla" and doc["robots"] == ["so101"] and doc["source"]["branch"] == "ckpt-30k"
    assert doc["interface"]["cameras"] == {"front": "observation.images.front", "wrist": "observation.images.wrist"}
    assert "smolvla" in m["controlStacks"] and m["estimate"]["usd"] > 0
    assert dsl.launched == [("model-smolvla_orange_30k", {"MODEL_IMPORT": "smolvla_orange_30k"})]
    names = lambda: [x["name"] for x in call(app, "GET", "/v1/catalog/models")[1]["items"]]  # noqa: E731
    catalog.invalidate()
    assert "smolvla_orange_30k" not in names()                         # not before its files are mirrored
    store.update(MODEL_KEY_PREFIX + "smolvla_orange_30k", MODEL_ITEM, {"status": "succeeded"})
    catalog.invalidate()
    assert "smolvla_orange_30k" in names()
    code, run = call(app, "POST", "/v1/runs", {"robot": "so101", "scene": "leisaac_kitchen_orange", "task": "pick_orange",
                                               "episodes": 1, "seed": 1, "controller": "smolvla",
                                               "model": "smolvla_orange_30k", "params": {"ENGINE": "mujoco"}})
    assert code == 202, run
    assert launcher.launched[-1][1]["MODEL_PREFIX"] == "models/hub/smolvla_orange_30k"
    # the import is listed, its cost reported, and it can be deleted with its files
    assert [x["name"] for x in call(app, "GET", "/v1/models")[1]["items"]] == ["smolvla_orange_30k"]
    assert any(i["kind"] == "model" for i in call(app, "GET", "/v1/costs")[1]["items"])
    assert call(app, "POST", "/v1/models", {"hub": "wsagi/SmolVLA-PickOrange", "robot": "so101",
                                            "name": "smolvla_orange_30k"})[0] == 409
    code, gone = call(app, "DELETE", "/v1/models/smolvla_orange_30k")
    assert code == 200 and gone["deleted"] and art.deleted == ["models/hub/smolvla_orange_30k"]
    assert call(app, "GET", "/v1/models/smolvla_orange_30k")[0] == 404


def test_model_import_validation():
    app, *_ = env()
    for body, code, words in (({"hub": "wsagi/x"}, 400, "'robot'"),
                              ({"hub": "not a repo", "robot": "so101"}, 400, "model id"),
                              ({"hub": "nobody/nothing", "robot": "so101"}, 404, "not found"),
                              ({"hub": "wsagi/x", "robot": "so101", "name": "Bad Name"}, 400, "'name'"),
                              ({"hub": "wsagi/x", "robot": "so101", "name": "smolvla_pickorange_15k"}, 409, "exists")):
        got, err = call(app, "POST", "/v1/models", body)
        assert got == code and words in err["error"], (body, err)
    for hub, words in ((ModelHub(gated=True), "gated"), (ModelHub({**CONFIG, "type": "nope"}), "no control stack"),
                       (ModelHub(files=[]), "no config.json"), (ModelHub(weights=30 * 2**30), "GiB"),
                       (ModelHub({"x": 1}), "policy type")):
        app, *_ = env(hub)
        got, err = call(app, "POST", "/v1/models", {"hub": "wsagi/some-policy", "robot": "so101"})
        assert got >= 400 and words in err["error"], (words, err)


def test_the_mirror_checks_every_file_and_writes_model_yaml_last(tmp_path):
    from robots_sim_dataset.model_import import mirror

    cfg, weights = json.dumps(CONFIG).encode(), b"\0" * 1000
    files = [{"name": "config.json", "url": "u/config.json", "blob": git_blob_id(cfg)},
             {"name": "model.safetensors", "url": "u/model.safetensors", "sha256": hashlib.sha256(weights).hexdigest()}]
    content = {"u/config.json": cfg, "u/model.safetensors": weights}

    def fetch(url, path):
        path.write_bytes(content[url])
        return hashlib.sha256(content[url]).hexdigest(), git_blob_id(content[url]), len(content[url])

    class S3:
        def __init__(self):
            self.keys = []

        def upload_file(self, path, bucket, key, ExtraArgs=None):
            self.keys.append(key)

        def put_object(self, Bucket, Key, Body, ContentType):
            self.keys.append(Key)
            self.body = Body

    from decimal import Decimal

    from robots_sim_dataset.model_import import plain

    s3 = S3()
    doc = plain({"name": "m", "policy_type": "smolvla", "inference": {"action_steps": Decimal("50"), "step_s": Decimal("0.0166")}})
    assert doc["inference"] == {"action_steps": 50, "step_s": 0.0166}                # as DynamoDB returns the item
    assert mirror(s3, "b", "models/hub/m", doc, files, tmp_path, fetch=fetch) == len(cfg) + 1000
    assert s3.keys == ["models/hub/m/fetched/config.json", "models/hub/m/fetched/model.safetensors", "models/hub/m/model.yaml"]
    assert b"policy_type: smolvla" in s3.body
    content["u/model.safetensors"] = b"tampered"
    s3 = S3()
    with pytest.raises(ValueError, match="sha256"):
        mirror(s3, "b", "models/hub/m", {"name": "m"}, files, tmp_path, fetch=fetch)
    assert "models/hub/m/model.yaml" not in s3.keys
