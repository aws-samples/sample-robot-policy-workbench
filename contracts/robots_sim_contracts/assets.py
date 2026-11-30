"""External package assets: large third-party files a package uses but the repository does not contain.

A package lists them in ``assets.yaml``; they are downloaded, checked against their SHA-256 and unpacked into the
package's ``fetched/`` folder (git-ignored). ``scripts/fetch_assets.py`` does it for development and the dev box;
``publish_packages.py`` does it before uploading, so every run gets the files through the normal package sync.

    assets:
      - name: kitchen_with_orange                 # informational
        url: https://github.com/LightwheelAI/leisaac/releases/download/v0.1.0/kitchen_with_orange.zip
        sha256: d314c54b63a17e91402bfaddf26e21ff614adf2430fa092b78897f15b8adea34
        dest: fetched/                            # relative to the package; must start with fetched/
        unzip: true                               # extract a .zip into dest (otherwise the file is saved there)
        licence: "Apache-2.0 (LeIsaac, LightwheelAI)"

      - name: model.safetensors                   # a large file only runs need (a model checkpoint's weights)
        url: https://huggingface.co/<repo>/resolve/<commit>/model.safetensors
        sha256: d1c4...
        dest: fetched/
        local: false                              # mirrored into the data bucket inside the AWS account at publish
        size: 906712520                           # bytes (informational: catalog, progress)

      - name: nova_carter                         # a USD from the Isaac Sim asset library, with everything it uses
        library: Isaac/Robots/NVIDIA/NovaCarter/nova_carter.usd
        manifest_sha256: 4c1e...                  # SHA-256 of the fetched file list + hashes (printed by the fetch)
        dest: fetched/isaac/                      # files keep their library path below dest
        licence: "NVIDIA Isaac Sim assets"

A ``library`` asset is copied from the versioned Isaac Sim asset library (``library_root``, default Isaac Sim 6.2)
together with its whole dependency tree: sublayers, references, payloads and every asset-valued attribute
(textures, MDL modules). It needs ``usd-core`` (pxr) to read the layers. The fetch writes
``<dest>/<library path>.manifest.json`` (every file and its SHA-256) and checks the manifest's own SHA-256 against
``manifest_sha256``; without a pin it prints the value to add. Packaged this way, the robot's USD is in the
package (and in S3 with it): the web app's 3D preview uses it.

A ``local: false`` asset is never downloaded to the machine that publishes (``fetch`` skips it): publishing has a
job in the AWS account copy it from its URL into the data bucket, verified against its SHA-256
(``infrastructure/scripts/mirror_assets.py``), and runs get it from there like any package file. Only what a run
needs and the publishing machine does not (model weights) is worth it; small files a validator reads stay local.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import urllib.request
import zipfile
from pathlib import Path

from .packages import PackageError, load_doc

FETCHED = "fetched"
ISAAC_LIBRARY_ROOT = "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.2"
USD_SUFFIXES = (".usd", ".usda", ".usdc")


def declared_assets(pkg_dir: Path) -> list[dict]:
    f = Path(pkg_dir) / "assets.yaml"
    if not f.exists():
        return []
    items = load_doc(f).get("assets") or []
    for a in items:
        if a.get("library"):
            lib = str(a["library"])
            if not a.get("dest") or "://" in lib or lib.startswith("/") or ".." in lib.split("/") or not lib.endswith(USD_SUFFIXES):
                raise PackageError(f"{f}: a library asset needs dest and a relative USD path in the asset library")
            pin = a.get("manifest_sha256")
            if pin is not None and not re.fullmatch(r"[0-9a-f]{64}", str(pin)):
                raise PackageError(f"{f}: manifest_sha256 of {lib} must be a 64-hex-digit SHA-256")
        else:
            for k in ("url", "sha256", "dest"):
                if not a.get(k):
                    raise PackageError(f"{f}: every asset needs url, sha256 and dest (or library and dest)")
            if not re.fullmatch(r"[0-9a-f]{64}", str(a["sha256"])) or set(str(a["sha256"])) == {"0"}:
                raise PackageError(f"{f}: sha256 of {a['url']} must be the file's 64-hex-digit SHA-256 (shasum -a 256)")
        if not str(a["dest"]).rstrip("/").split("/")[0] == FETCHED:
            raise PackageError(f"{f}: dest {a['dest']!r} must be inside {FETCHED}/ (git-ignored)")
    return items


def _asset_id(a: dict) -> str:
    if a.get("library"):
        key = f"{a.get('library_root', ISAAC_LIBRARY_ROOT)}/{a['library']}:{a.get('manifest_sha256', '')}"
        return hashlib.sha256(key.encode()).hexdigest()
    # content and file name: two declared files can have the same bytes (a model's normaliser and unnormaliser
    # statistics), and each must still be installed
    return hashlib.sha256(f"{a['sha256']}:{a['dest']}:{Path(a['url']).name}".encode()).hexdigest()


def _marker(pkg_dir: Path, a: dict) -> Path:
    return Path(pkg_dir) / FETCHED / f".{_asset_id(a)[:16]}.done"


def library_file(pkg_dir: Path, a: dict) -> Path:
    """Where a library asset's root USD lands in the package."""
    return Path(pkg_dir) / a["dest"] / a["library"]


def is_local(a: dict) -> bool:
    """Is this asset downloaded where packages are fetched (False: mirrored into the data bucket in AWS only)?"""
    return a.get("local", True) is not False


def remote_assets(pkg_dir: Path) -> list[dict]:
    """The ``local: false`` assets of a package: mirrored in the AWS account at publish, never fetched locally."""
    return [a for a in declared_assets(pkg_dir) if not is_local(a)]


def asset_key(a: dict) -> str:
    """Package-relative path of a URL asset (``fetched/model.safetensors``): its key under the package in S3."""
    return f"{str(a['dest']).rstrip('/')}/{Path(a['url']).name}"


def library_assets(pkg_dir: Path) -> list[dict]:
    return [a for a in declared_assets(pkg_dir) if a.get("library")]


def is_fetched(pkg_dir: Path) -> bool:
    return all(_marker(pkg_dir, a).exists() for a in declared_assets(pkg_dir) if is_local(a))


def is_external(pkg_dir: Path, rel_path: str) -> bool:
    """Is this package-relative path provided by an external asset (so it may be absent before fetching)?"""
    try:
        declared = bool(declared_assets(pkg_dir))
    except PackageError:
        return False                    # a broken assets.yaml is reported by the validator's own check
    return declared and str(rel_path).split("/")[0] == FETCHED


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _layer_dependencies(path: Path) -> list[str]:
    """Every asset path a USD layer uses: sublayers, references, payloads and asset-valued attributes."""
    from pxr import Sdf

    layer = Sdf.Layer.FindOrOpen(str(path))
    if layer is None:
        raise PackageError(f"{path}: not a readable USD layer")
    deps = list(layer.GetCompositionAssetDependencies())

    def visit(spec_path):
        spec = layer.GetObjectAtPath(spec_path)
        for attr in getattr(spec, "attributes", []) or []:
            values = attr.default if isinstance(attr.default, (list, tuple)) else [attr.default]
            for v in values:
                if isinstance(v, Sdf.AssetPath) and v.path:
                    deps.append(v.path)

    layer.Traverse(Sdf.Path.absoluteRootPath, visit)
    return deps


def fetch_library(a: dict, dest: Path, cache_dir: Path, log=print) -> dict[str, str]:
    """Copy a USD from the asset library with its dependency tree into ``dest`` (library-relative paths kept).
    Returns {relative path: sha256}. Files are cached under ``cache_dir/library`` across packages and runs.
    Dependencies that are not files of the library (absolute paths, other URLs, Kit's built-in MDL modules such
    as ``OmniPBR.mdl``) are left to the runtime, as Isaac Sim resolves them itself."""
    import posixpath

    try:
        import pxr  # noqa: F401
    except ImportError as e:
        raise PackageError(f"library asset {a['library']}: needs usd-core to read USD layers "
                           "(pip install -r infrastructure/cdk/requirements.txt)") from e
    root = str(a.get("library_root", ISAAC_LIBRARY_ROOT)).rstrip("/")
    cache = cache_dir / "library" / hashlib.sha256(root.encode()).hexdigest()[:12]
    files: dict[str, str] = {}
    todo, seen = [posixpath.normpath(a["library"])], set()
    while todo:
        rel = todo.pop()
        if rel in seen:
            continue
        seen.add(rel)
        cached = cache / rel
        if cached.with_name(cached.name + ".missing").exists():
            continue                                                # known not to be in the library
        if not cached.exists():
            cached.parent.mkdir(parents=True, exist_ok=True)
            tmp = cached.with_name(cached.name + ".part")
            try:
                with urllib.request.urlopen(f"{root}/{rel}", timeout=120) as r, open(tmp, "wb") as f:  # noqa: S310
                    shutil.copyfileobj(r, f)
            except Exception as e:  # noqa: BLE001 - a missing optional texture must not stop the copy
                if rel == posixpath.normpath(a["library"]):
                    raise PackageError(f"{root}/{rel}: {e}") from e
                log(f"  {rel}: not in the library ({e}); skipped")
                if "404" in str(e):
                    cached.with_name(cached.name + ".missing").write_text(str(e))
                continue
            tmp.rename(cached)
        out = dest / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(cached, out)
        files[rel] = _sha256(out)
        if len(files) % 100 == 0:
            log(f"  {a['library']}: {len(files)} files")
        if rel.endswith(USD_SUFFIXES):
            for dep in _layer_dependencies(out):
                # other URLs and absolute paths are not library files; a bare built-in MDL module (OmniPBR.mdl)
                # is tried next to the layer and skipped when absent (Isaac Sim provides it)
                if not dep or "://" in dep or dep.startswith("/") or "<" in dep:
                    continue
                todo.append(posixpath.normpath(posixpath.join(posixpath.dirname(rel), dep)))
    return files


def manifest_sha256(files: dict[str, str]) -> str:
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def fetch(pkg_dir: Path, cache_dir: Path, log=print) -> int:
    """Download, verify and unpack a package's assets (idempotent). Returns how many were installed."""
    n = 0
    current = {_marker(pkg_dir, a).name for a in declared_assets(pkg_dir) if is_local(a)}
    for old in (Path(pkg_dir) / FETCHED).glob(".*.done"):       # markers of assets no longer declared (or re-pinned)
        if old.name not in current:
            old.unlink()
    for a in declared_assets(pkg_dir):
        if not is_local(a):
            continue                                  # mirrored in the AWS account at publish (mirror_assets.py)
        marker = _marker(pkg_dir, a)
        if marker.exists():
            continue
        if a.get("library"):
            dest = Path(pkg_dir) / a["dest"]
            log(f"copying {a['library']} and its dependencies from the asset library")
            files = fetch_library(a, dest, cache_dir, log)
            digest = manifest_sha256(files)
            pin = a.get("manifest_sha256")
            if pin and pin != digest:
                raise PackageError(f"{a['library']}: manifest sha256 {digest} does not match the pinned {pin} "
                                   "(the library content changed)")
            manifest = library_file(pkg_dir, a).with_name(Path(a["library"]).name + ".manifest.json")
            manifest.write_text(json.dumps({"library_root": a.get("library_root", ISAAC_LIBRARY_ROOT),
                                            "library": a["library"], "manifest_sha256": digest, "files": files},
                                           indent=1, sort_keys=True))
            total = sum((dest / f).stat().st_size for f in files)
            log(f"installed {a.get('name') or a['library']}: {len(files)} files, {total / 1e6:.0f} MB -> {dest}"
                + ("" if pin else f"; pin it with manifest_sha256: {digest}"))
            marker.write_text(a["library"] + "\n")
            n += 1
            continue
        cache_dir.mkdir(parents=True, exist_ok=True)
        cached = cache_dir / f"{a['sha256']}-{Path(a['url']).name}"
        if not cached.exists() or _sha256(cached) != a["sha256"]:
            log(f"downloading {a['url']}")
            tmp = cached.with_suffix(cached.suffix + ".part")
            with urllib.request.urlopen(a["url"], timeout=120) as r, open(tmp, "wb") as f:  # noqa: S310 - pinned URL + hash
                shutil.copyfileobj(r, f)
            got = _sha256(tmp)
            if got != a["sha256"]:
                tmp.unlink()
                raise PackageError(f"{a['url']}: sha256 {got} does not match the pinned {a['sha256']}")
            tmp.rename(cached)
        dest = Path(pkg_dir) / a["dest"]
        dest.mkdir(parents=True, exist_ok=True)
        if a.get("unzip"):
            with zipfile.ZipFile(cached) as z:
                for member in z.namelist():                     # no absolute paths or .. escapes
                    if member.startswith("/") or ".." in Path(member).parts:
                        raise PackageError(f"{cached.name}: unsafe path {member!r}")
                z.extractall(dest)
        else:
            shutil.copy2(cached, dest / Path(a["url"]).name)
        marker.write_text(a["url"] + "\n")
        log(f"installed {a.get('name') or Path(a['url']).name} -> {dest}")
        n += 1
    return n
