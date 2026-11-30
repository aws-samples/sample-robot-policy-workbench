"""local: false assets (model weights): never fetched where packages are developed, mirrored into the bucket in
the AWS account (infrastructure/scripts/mirror_assets.py), verified against their pinned SHA-256."""
from __future__ import annotations

import hashlib
import io
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "infrastructure" / "scripts"))

from robots_sim_contracts import assets  # noqa: E402


def _pkg(tmp: Path, files: dict[str, bytes], remote: set[str]) -> Path:
    pkg = tmp / "pkg"
    pkg.mkdir()
    lines = ["assets:"]
    for name, data in files.items():
        (tmp / name).write_bytes(data)
        lines.append(f"  - {{url: '{(tmp / name).as_uri()}', sha256: '{hashlib.sha256(data).hexdigest()}', dest: fetched/"
                     + (", local: false" if name in remote else "") + "}")
    (pkg / "assets.yaml").write_text("\n".join(lines) + "\n")
    return pkg


def test_local_false_assets_are_never_fetched_here(tmp_path):
    pkg = _pkg(tmp_path, {"config.json": b"{}", "model.safetensors": b"x" * 1000}, remote={"model.safetensors"})
    assert assets.fetch(pkg, tmp_path / "cache", log=lambda *_: None) == 1
    assert sorted(p.name for p in (pkg / "fetched").iterdir() if not p.name.startswith(".")) == ["config.json"]
    assert assets.is_fetched(pkg)
    assert [assets.asset_key(a) for a in assets.remote_assets(pkg)] == ["fetched/model.safetensors"]
    assert not list((tmp_path / "cache").glob("*model.safetensors"))       # not even cached


def test_reference_models_keep_only_small_files_local():
    for y in sorted((ROOT / "packages" / "models").glob("*/assets.yaml")):
        remote = [assets.asset_key(a) for a in assets.remote_assets(y.parent)]
        assert remote == ["fetched/model.safetensors"], y
        assert {a["dest"] for a in assets.declared_assets(y.parent)} == {"fetched/"}


class FakeS3:
    """The S3 calls mirror_assets.py makes, in memory."""

    class exceptions:  # noqa: N801
        pass

    def __init__(self):
        self.objects: dict[str, dict] = {}
        self.downloads_from_bucket = 0

    def head_object(self, Bucket, Key):
        from botocore.exceptions import ClientError

        if Key not in self.objects:
            raise ClientError({"Error": {"Code": "404"}}, "HeadObject")
        o = self.objects[Key]
        return {"ContentLength": len(o["body"]), "Metadata": dict(o["meta"]), "ContentType": o.get("type")}

    def get_object(self, Bucket, Key):
        self.downloads_from_bucket += 1
        return {"Body": io.BytesIO(self.objects[Key]["body"])}

    def copy_object(self, Bucket, Key, CopySource, Metadata, MetadataDirective, ContentType):
        self.objects[Key] = {**self.objects[CopySource["Key"]], "meta": Metadata}

    def upload_file(self, path, bucket, key, ExtraArgs, Config):
        self.objects[key] = {"body": Path(path).read_bytes(), "meta": ExtraArgs["Metadata"], "type": ExtraArgs["ContentType"]}


def test_mirror_downloads_verifies_or_skips(tmp_path, monkeypatch, capsys):
    import mirror_assets as m

    data = b"weights" * 1000
    good = hashlib.sha256(data).hexdigest()
    (tmp_path / "w.safetensors").write_bytes(data)
    url = (tmp_path / "w.safetensors").as_uri()
    s3 = FakeS3()
    a = {"key": "packages/models/x/fetched/w.safetensors", "url": url, "sha256": good}
    assert m.mirror(s3, "b", a) == "mirrored" and s3.objects[a["key"]]["meta"]["sha256"] == good
    assert m.mirror(s3, "b", a) == "present" and s3.downloads_from_bucket == 0
    # uploaded before mirroring existed (no recorded hash): hashed in the bucket, not downloaded again
    s3.objects["packages/models/y/fetched/w.safetensors"] = {"body": data, "meta": {}}
    b = {**a, "key": "packages/models/y/fetched/w.safetensors", "url": "https://unreachable.invalid/w"}
    assert m.mirror(s3, "b", b) == "verified" and s3.objects[b["key"]]["meta"]["sha256"] == good
    # a source that does not match its pin: refused, nothing written
    bad = {**a, "key": "packages/models/z/fetched/w.safetensors", "sha256": "0" * 64}
    with pytest.raises(ValueError, match="does not match"):
        m.mirror(s3, "b", bad)
    assert bad["key"] not in s3.objects
    # the whole job: only package keys, a JSON summary, non-zero exit on a failure
    req = tmp_path / "req.json"
    req.write_text(json.dumps({"assets": [a, bad, {**a, "key": "runs/r/x"}]}))
    monkeypatch.setattr(m.boto3, "client", lambda *_a, **_k: s3)
    monkeypatch.setattr(sys, "argv", ["mirror_assets.py", "--bucket", "b", "--request", str(req)])
    assert m.main() == 1
    out = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert out["present"] == 1 and len(out["failed"]) == 2 and any("only package keys" in f for f in out["failed"])


def test_publish_plans_the_mirror_and_skips_local_copies():
    import publish_packages as p

    plan = p.remote_plan(ROOT / "packages", "packages")
    keys = sorted(x["key"] for x in plan)
    assert keys == sorted(f"packages/models/{n}/fetched/model.safetensors" for n in (
        "smolvla_pickorange_15k", "smolvla_pickorange_30k", "smolvla_pickorange_mimic", "smolvla_pickorange_mp_v2"))
    assert all(x["url"].startswith("https://huggingface.co/") and "/resolve/" in x["url"] for x in plan)
    assert all(x["size"] == 906712520 for x in plan)
