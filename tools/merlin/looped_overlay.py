# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Merlin Contributors
"""Resolve, download, and verify pinned HuggingFace looped overlay artifacts."""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any


def overlay_entry(repo: Path, key: str) -> dict[str, Any]:
    """Return the pinned ``release/download-sizes.json`` entry under ``looped_overlays[key]``."""
    sizes_path = Path(repo) / "release" / "download-sizes.json"
    try:
        table = json.loads(sizes_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"failed to read {sizes_path}: {exc}") from exc
    entry = (table.get("looped_overlays") or {}).get(key)
    if not isinstance(entry, dict) or not entry.get("repo") or not entry.get("revision"):
        raise ValueError(f"{sizes_path} has no pinned looped_overlays.{key!r} entry")
    return dict(entry)


def parse_sha256_list(path: Path) -> dict[str, str]:
    """Parse a sha256sum manifest file into ``{relative_filename: lower_hex_digest}``."""
    out: dict[str, str] = {}
    if not Path(path).is_file():
        return out
    for raw in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        match = re.match(r"([0-9a-fA-F]{64})\s+\*?(.+)$", line)
        if match:
            out[match.group(2).strip()] = match.group(1).lower()
    return out


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_overlay_dir(d: Path, sha_list: Path) -> tuple[bool, list[str]]:
    """Verify every file named in ``sha_list`` exists under ``d`` and matches its SHA-256."""
    expected = parse_sha256_list(sha_list)
    if not expected:
        return False, [f"empty or missing checksum manifest: {sha_list}"]
    if not Path(d).is_dir():
        return False, [f"overlay directory does not exist: {d}"]
    bad: list[str] = []
    for rel_name, want_hex in expected.items():
        fpath = Path(d) / rel_name
        if not fpath.is_file():
            bad.append(f"missing {rel_name}")
            continue
        got_hex = _sha256_file(fpath)
        if got_hex != want_hex:
            bad.append(f"checksum mismatch on {rel_name}: got {got_hex[:12]} want {want_hex[:12]}")
    return (not bad), bad


def _hf_cache_snapshot(
    repo_id: str,
    revision: str,
    caller_env: dict[str, str],
) -> Path | None:
    """Look up an already-cached local HuggingFace snapshot without network I/O."""
    repo_folder = f"models--{repo_id.replace('/', '--')}"
    roots: list[Path] = []
    for env in (caller_env, os.environ):
        hub_cache = (env.get("HF_HUB_CACHE") or "").strip()
        if hub_cache:
            roots.append(Path(hub_cache).expanduser())
        hf_home = (env.get("HF_HOME") or "").strip()
        if hf_home:
            roots.append(Path(hf_home).expanduser() / "hub")
        home = (env.get("HOME") or "").strip()
        if home:
            roots.append(Path(home).expanduser() / ".cache" / "huggingface" / "hub")
    roots.append(Path.home() / ".cache" / "huggingface" / "hub")

    seen: set[Path] = set()
    for root in roots:
        if root in seen:
            continue
        seen.add(root)
        snap = root / repo_folder / "snapshots" / revision
        if snap.is_dir():
            return snap

    try:
        from huggingface_hub import snapshot_download  # lazy optional dependency
    except ImportError:
        return None
    try:
        cache_dir = (caller_env.get("HF_HUB_CACHE") or "").strip() or (
            str(Path(caller_env["HF_HOME"]).expanduser() / "hub")
            if (caller_env.get("HF_HOME") or "").strip()
            else None
        )
        snap_str = snapshot_download(
            repo_id=repo_id,
            revision=revision,
            cache_dir=cache_dir,
            local_files_only=True,
        )
        snap_path = Path(snap_str)
        return snap_path if snap_path.is_dir() else None
    except Exception:
        return None


def resolve_looped_overlay(
    spec: dict[str, Any],
    ckpt: str,
    cache_root: str,
    repo: Path,
    caller_env: dict[str, str],
) -> dict[str, Any]:
    """Resolve overlay artifact paths deterministically across override, sibling, Merlin, and HF caches."""
    key = str(spec.get("key") or "").strip()
    adapters = str(spec.get("adapters") or "").strip()
    mtp = str(spec.get("mtp") or "").strip()
    scales = str(spec.get("scales") or "").strip()
    sha_rel = str(spec.get("sha256_list") or "").strip()
    if not (key and adapters and mtp and scales and sha_rel):
        raise ValueError(f"incomplete profile.looped_overlay specification: {spec!r}")

    entry = overlay_entry(repo, key)
    repo_id = str(spec.get("repo") or entry["repo"])
    revision = str(entry["revision"])
    sha_path = Path(sha_rel) if Path(sha_rel).is_absolute() else (Path(repo) / sha_rel)

    manifest_files = list(parse_sha256_list(sha_path).keys())
    required_files: list[str] = []
    for name in [adapters, mtp, scales, *manifest_files]:
        if name not in required_files:
            required_files.append(name)

    def _has_required(d: Path) -> bool:
        return d.is_dir() and all((d / name).is_file() for name in required_files)

    merlin_cache_dir = Path(cache_root) / "looped-overlays" / key / revision
    override = (caller_env.get("MERLIN_LOOPED_OVERLAY_DIR") or "").strip()
    target_dir: Path | None = None
    cached = False

    if override:
        cand = Path(override).expanduser()
        if not cand.is_dir():
            raise ValueError(f"MERLIN_LOOPED_OVERLAY_DIR directory not found: {cand}")
        target_dir = cand
        cached = _has_required(cand)
    else:
        ckpt_path = Path(ckpt)
        candidates = [
            ckpt_path,
            ckpt_path.parent / repo_id.split("/")[-1],
            merlin_cache_dir,
        ]
        for cand in candidates:
            if _has_required(cand):
                target_dir = cand
                cached = True
                break
        if target_dir is None:
            hf_snap = _hf_cache_snapshot(repo_id, revision, caller_env)
            if hf_snap is not None and _has_required(hf_snap):
                target_dir = hf_snap
                cached = True
        if target_dir is None:
            target_dir = merlin_cache_dir
            cached = False

    return {
        "key": key,
        "repo": repo_id,
        "revision": revision,
        "target_dir": str(target_dir),
        "cached": cached,
        "adapters": str(target_dir / adapters),
        "mtp": str(target_dir / mtp),
        "scales": str(target_dir / scales),
        "sha256_list": str(sha_path),
        "required_files": required_files,
    }


def ensure_looped_overlay(resolved: dict[str, Any], caller_env: dict[str, str]) -> None:
    """Materialize any missing pinned overlay files from HuggingFace and verify SHA-256 digests."""
    target_dir = Path(resolved["target_dir"])
    required = list(resolved.get("required_files") or ())
    missing = [name for name in required if not (target_dir / name).is_file()]
    if missing:
        if (caller_env.get("HF_HUB_OFFLINE") or "").strip() == "1":
            raise RuntimeError(
                f"Looped overlay {resolved['repo']}@{resolved['revision']} is missing in {target_dir} "
                f"while HF_HUB_OFFLINE=1 (missing: {', '.join(missing)}); pre-cache it or set MERLIN_LOOPED_OVERLAY_DIR"
            )
        try:
            from huggingface_hub import snapshot_download
        except ImportError as exc:
            raise RuntimeError(
                "huggingface_hub is required to download pinned looped overlay artifacts automatically"
            ) from exc
        target_dir.mkdir(parents=True, exist_ok=True)
        token = (
            (caller_env.get("HF_TOKEN") or "").strip()
            or (caller_env.get("HUGGING_FACE_HUB_TOKEN") or "").strip()
            or None
        )
        snapshot_download(
            repo_id=resolved["repo"],
            revision=resolved["revision"],
            local_dir=str(target_dir),
            token=token,
        )

    sha_list = Path(resolved["sha256_list"])
    ok, bad = verify_overlay_dir(target_dir, sha_list)
    if not ok:
        raise RuntimeError(
            f"Looped overlay SHA-256 verification failed in {target_dir}:\n  " + "\n  ".join(bad)
        )
