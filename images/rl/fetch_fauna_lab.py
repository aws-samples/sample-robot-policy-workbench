"""Fetch fauna-lab (Fauna Robotics, Apache-2.0) at a pinned commit into a folder, at image build time.

``git`` and ``git-lfs`` are not needed: the commit's source archive holds the code and Git LFS *pointer* files for the
robot model and the example checkpoints; each pointer names the SHA-256 and size of the real file, which is downloaded from
GitHub's LFS media endpoint and checked against them.

    python fetch_fauna_lab.py <commit> <dest-folder>
"""
from __future__ import annotations

import hashlib
import io
import re
import sys
import tarfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = "Fauna-Robotics/fauna-lab"
POINTER = re.compile(rb"^version https://git-lfs\.github\.com/spec/v1\noid sha256:([0-9a-f]{64})\nsize (\d+)\n?$")


def _get(url: str, tries: int = 4) -> bytes:
    last: Exception | None = None
    for i in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001 - retried, then raised
            last = e
    raise RuntimeError(f"{url}: {last!r}")


def fetch(commit: str, dest: Path) -> dict:
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise SystemExit(f"{commit!r} is not a full commit hash")
    dest.mkdir(parents=True, exist_ok=True)
    data = _get(f"https://codeload.github.com/{REPO}/tar.gz/{commit}")
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tf:
        top = tf.getmembers()[0].name.split("/")[0]
        for m in tf.getmembers():
            rel = Path(m.name).relative_to(top)
            if str(rel) == "." or ".." in rel.parts:
                continue
            if m.isdir():
                (dest / rel).mkdir(parents=True, exist_ok=True)
            elif m.isfile():
                (dest / rel).parent.mkdir(parents=True, exist_ok=True)
                (dest / rel).write_bytes(tf.extractfile(m).read())          # type: ignore[union-attr]
    todo = []
    for p in dest.rglob("*"):
        if p.is_file() and p.stat().st_size < 400:
            m = POINTER.match(p.read_bytes())
            if m:
                todo.append((p, m.group(1).decode(), int(m.group(2))))

    def one(item: tuple[Path, str, int]) -> str:
        p, oid, size = item
        body = _get(f"https://media.githubusercontent.com/media/{REPO}/{commit}/{p.relative_to(dest).as_posix()}")
        if len(body) != size or hashlib.sha256(body).hexdigest() != oid:
            raise RuntimeError(f"{p.relative_to(dest)}: the download does not match its LFS pointer")
        p.write_bytes(body)
        return p.relative_to(dest).as_posix()

    with ThreadPoolExecutor(8) as ex:
        done = list(ex.map(one, todo))
    print(f"fauna-lab {commit}: {len(done)} LFS files resolved into {dest}")
    return {"commit": commit, "lfs_files": len(done)}


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    fetch(sys.argv[1], Path(sys.argv[2]))
