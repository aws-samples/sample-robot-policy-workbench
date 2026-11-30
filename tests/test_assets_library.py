"""assets.yaml library assets: a USD copied from an asset library with its dependency tree, pinned by manifest."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("pxr")

from robots_sim_contracts import assets  # noqa: E402
from robots_sim_contracts.packages import PackageError  # noqa: E402


def _library(root: Path) -> None:
    (root / "Robots/Bot/Parts").mkdir(parents=True)
    (root / "Robots/Bot/Textures").mkdir(parents=True)
    (root / "Robots/Bot/Textures/base.png").write_bytes(b"\x89PNG fake")
    (root / "Robots/Bot/Parts/body.usda").write_text('''#usda 1.0
def Material "M" {
    def Shader "S" {
        uniform token info:id = "UsdPreviewSurface"
        asset inputs:file = @../Textures/base.png@
    }
}
def Cube "Body" {}
''')
    (root / "Robots/Bot/bot.usda").write_text('''#usda 1.0
(
    defaultPrim = "Bot"
)
def Xform "Bot" (prepend references = @./Parts/body.usda@) {}
''')


def _pkg(tmp: Path, lib: Path, pin: str | None = None) -> Path:
    pkg = tmp / "pkg"
    pkg.mkdir(parents=True, exist_ok=True)
    pin_line = f"\n    manifest_sha256: {pin}" if pin else ""
    (pkg / "assets.yaml").write_text(f"""assets:
  - name: bot
    library: Robots/Bot/bot.usda
    library_root: {lib.as_uri()}{pin_line}
    dest: fetched/lib/
""")
    return pkg


def test_library_asset_copies_the_dependency_tree_and_pins_it(tmp_path):
    lib = tmp_path / "library"
    _library(lib)
    logs: list[str] = []
    pkg = _pkg(tmp_path, lib)
    assert assets.fetch(pkg, tmp_path / "cache", log=logs.append) == 1
    out = pkg / "fetched/lib/Robots/Bot"
    assert (out / "bot.usda").exists() and (out / "Parts/body.usda").exists() and (out / "Textures/base.png").exists()
    manifest = json.loads((out / "bot.usda.manifest.json").read_text())
    assert set(manifest["files"]) == {"Robots/Bot/bot.usda", "Robots/Bot/Parts/body.usda", "Robots/Bot/Textures/base.png"}
    assert any("pin it with manifest_sha256" in line for line in logs)
    assert assets.library_file(pkg, assets.library_assets(pkg)[0]) == out / "bot.usda"
    # pinned: a re-fetch verifies; a change in the library is refused
    pinned = _pkg(tmp_path / "b", lib, pin=manifest["manifest_sha256"])
    assert assets.fetch(pinned, tmp_path / "cache", log=lambda *_: None) == 1
    (lib / "Robots/Bot/Textures/base.png").write_bytes(b"changed")
    changed = _pkg(tmp_path / "c", lib, pin=manifest["manifest_sha256"])
    with pytest.raises(PackageError, match="does not match"):
        assets.fetch(changed, tmp_path / "cache2", log=lambda *_: None)


def test_library_asset_paths_are_validated(tmp_path):
    (tmp_path / "assets.yaml").write_text("assets:\n  - {library: ../escape.usd, dest: fetched/}\n")
    with pytest.raises(PackageError, match="relative USD path"):
        assets.declared_assets(tmp_path)
