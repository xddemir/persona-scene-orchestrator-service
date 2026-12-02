"""out/manifest.json: one entry per scene, the first file Unity reads.

    {"P01": {"status": "ok",
             "sky_mode": "panorama",
             "files": ["scene_spec.json", "skybox_48213.png", "skybox_48213.json"],
             "updated_at": "2026-10-01T12:00:00Z"}}

status is ok | failed | fallback:

    ok        the scene as requested
    fallback  the panorama could not be made, so the spec was written with the
              procedural sky instead; Unity can still render the scene
    failed    there is no usable scene

sky_mode is the mode of the spec on disk, so "procedural" for a fallback.
Entries that are not ok carry an "error". File names are relative to
out/<scene_id>/. Unity never has to know whether generation worked: it shows
the image when the spec names one, and the spec's procedural sky when not.

An entry may also carry "slurm_job_id" and "seed": a skybox job that was
submitted and not seen to finish (the scene is still being generated, the
process was killed, or the SSH connection dropped). The next run of that scene
waits for that job instead of submitting another.

Every scene whose spec was built also records where it was placed, so it can
be shown later which list of places, and which flag, it was made with:

    "place": {"id": "forest_lake", "status": "candidate",
              "allow_candidates": true, "places_sha256": "3f9a..."}

status is the place's in places_v1.yaml as the server had loaded it, and
places_sha256 the hash of that file's bytes. A headset review scene
(place-<id>) and the baseline also have "forced": true: their place was
named, not picked.

A usable entry (ok or fallback) records the SHA-256 of the files Unity builds
the scene from, as written:

    "spec_sha256": "9c1e...",   of scene_spec.json
    "sky_sha256": "41d0..."     of the skybox PNG; null when there is none

Such a scene is frozen: participants see it, and a partner sees it again in
their own session, so it is never built again (409 on POST /scenes, skipped by
the batch runner, not rebuilt when Unity asks). Only the development switch
allow_overwrite in the config, or a CLI's --force, lets it be replaced.
"""

from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path
from typing import Any, Literal

from .models import SkyMode
from .outputs import scene_dir, utc_now_iso, write_json

ManifestStatus = Literal["ok", "failed", "fallback"]

# Statuses of a scene Unity can render, and so may already have shown.
USABLE: tuple[str, ...] = ("ok", "fallback")
SPEC_FILE = "scene_spec.json"


class SceneFrozen(Exception):
    """The scene exists and may not be built again."""

    def __init__(self, scene_id: str) -> None:
        super().__init__(
            f"{scene_id} already exists and is frozen: a scene is never built again once "
            "it is made, so every participant who sees it sees the same one. For "
            "development only, set allow_overwrite: true in the config (or pass --force)."
        )
        self.scene_id = scene_id


def is_frozen(entry: dict[str, Any] | None) -> bool:
    """Whether a manifest entry is a finished scene that may not be replaced."""
    return entry is not None and entry.get("status") in USABLE


def check_not_frozen(out_dir: Path, scene_id: str, *, allow_overwrite: bool = False) -> None:
    """Raise SceneFrozen if the scene exists and overwriting is not allowed."""
    if not allow_overwrite and is_frozen(read_manifest(out_dir).get(scene_id)):
        raise SceneFrozen(scene_id)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def scene_hashes(out_dir: Path, scene_id: str, files: list[str]) -> dict[str, str | None]:
    """spec_sha256 and sky_sha256 of a scene's files as they are on disk now."""
    folder = scene_dir(out_dir, scene_id)
    pngs = [name for name in files if name.endswith(".png")]
    return {
        "spec_sha256": file_sha256(folder / SPEC_FILE),
        "sky_sha256": file_sha256(folder / pngs[0]) if pngs else None,
    }

# Read-modify-write of one shared file: one writer at a time within a process.
_LOCK = threading.Lock()


def manifest_path(out_dir: Path) -> Path:
    return Path(out_dir) / "manifest.json"


def read_manifest(out_dir: Path) -> dict[str, Any]:
    path = manifest_path(out_dir)
    if not path.is_file():
        return {}
    # utf-8-sig tolerates a BOM from Windows tooling; files we write have none.
    return json.loads(path.read_text(encoding="utf-8-sig"))


def update_manifest(
    out_dir: Path,
    scene_id: str,
    status: ManifestStatus,
    sky_mode: SkyMode,
    files: list[str],
    error: str | None = None,
    *,
    slurm_job_id: str | None = None,
    seed: int | None = None,
    provenance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "status": status,
        "sky_mode": sky_mode,
        "files": list(files),
        "updated_at": utc_now_iso(),
    }
    if error is not None:
        entry["error"] = error
    if slurm_job_id is not None:
        # The seed says which request the job belongs to.
        entry["slurm_job_id"] = slurm_job_id
        entry["seed"] = seed
    if provenance:
        entry.update(provenance)
    if status in USABLE:
        # The manifest is written after the files, so these are the final ones.
        entry.update(scene_hashes(out_dir, scene_id, files))
    with _LOCK:
        manifest = read_manifest(out_dir)
        manifest[scene_id] = entry
        write_json(manifest_path(out_dir), dict(sorted(manifest.items())))
    return entry


def record_hashes(out_dir: Path, scene_id: str) -> dict[str, Any]:
    """Add the hashes to a usable entry written before they were kept. The
    files are not touched, and hashes already there are never replaced."""
    with _LOCK:
        manifest = read_manifest(out_dir)
        entry = manifest.get(scene_id)
        if not is_frozen(entry):
            raise ValueError(f"{scene_id} is not a finished scene in the manifest")
        if "spec_sha256" not in entry:
            entry.update(scene_hashes(out_dir, scene_id, entry.get("files", [])))
            write_json(manifest_path(out_dir), dict(sorted(manifest.items())))
        return entry
