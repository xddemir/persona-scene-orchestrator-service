"""The study's own scenes and files: the baseline, session plans, the orders.

    python -m scene_orchestrator.study baseline                     # at open_meadow
    python -m scene_orchestrator.study baseline --place forest_lake --sky-mode procedural
    python -m scene_orchestrator.study session-plan P01 --partner P04 --order BAC
    python -m scene_orchestrator.study orders --n 18 --seed 20261202
    python -m scene_orchestrator.study hashes                       # scenes made before hashes

baseline builds the scene "baseline" (condition C, the same for everyone):
a neutral persona (all five traits 0.5) at a place named by hand, through the
same pipeline as a participant's scene. Its seed is derived from the id
"baseline", like a participant's. It is frozen like any scene; --force
(development only) builds it again, e.g. once the place is decided.

session-plan writes study/sessions/<participant>.json (see sessions.py),
orders writes study/orders.csv: n slots, each of the six orders n/6 times,
shuffled with the seed, and an empty participant column to fill in as
participants take the slots. Neither ever overwrites an existing file.

hashes adds spec_sha256 and sky_sha256 to manifest entries written before
they were recorded. It reads the files as they are and changes none.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path
from typing import get_args

from .clients.image_gen import SlurmImageGenClient
from .config import ConfigError, load_config
from .manifest import SceneFrozen, is_frozen, read_manifest, record_hashes
from .mapping.places import Place, PlacesError
from .mapping.rule_mapper import PLACES, RuleSpecMapper
from .models import SkyMode
from .pipeline import SceneOutcome, ScenePipeline
from .places import NeutralAdapter
from .sessions import BASELINE_ID, ORDERS, SessionError, make_plan, write_orders, write_plan

# Neutral and open; the final choice is the supervisor's, so it is a parameter.
DEFAULT_BASELINE_PLACE = "open_meadow"


class StudyError(Exception):
    """The command can't be run as given. The message says why."""


def make_baseline(
    out_dir: Path,
    place: Place,
    image_gen: SlurmImageGenClient | None,
    *,
    sky_mode: SkyMode = "panorama",
    allow_candidates: bool = False,
    allow_overwrite: bool = False,
) -> SceneOutcome:
    """Build and register the baseline scene at this place.

    Raises SceneFrozen if it exists and may not be replaced, StudyError for a
    place the study may not use."""
    if place.status == "rejected":
        raise StudyError(f"{place.id} was rejected in the headset; pick another place")
    if place.status == "candidate" and not allow_candidates:
        raise StudyError(
            f"{place.id} is still a candidate and the config does not allow candidates"
        )
    mapper = RuleSpecMapper(allow_candidates=allow_candidates, place_id=place.id)
    pipeline = ScenePipeline(
        image_gen, out_dir, adapter=NeutralAdapter(), mapper=mapper,
        allow_overwrite=allow_overwrite,
    )
    return pipeline.run({"participant_id": BASELINE_ID}, BASELINE_ID, None, sky_mode)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m scene_orchestrator.study",
        description="The baseline scene, session plans and the order list.",
    )
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", type=Path, default=None, help="instead of the default config")
    commands = parser.add_subparsers(dest="command", required=True)

    baseline = commands.add_parser(
        "baseline", parents=[common], help='build the scene "baseline" (condition C)'
    )
    baseline.add_argument(
        "--place", default=DEFAULT_BASELINE_PLACE,
        help=f"a place of places_v1.yaml (default: {DEFAULT_BASELINE_PLACE})",
    )
    baseline.add_argument("--sky-mode", choices=get_args(SkyMode), default="panorama")
    baseline.add_argument(
        "--force", action="store_true", help="development only: replace an existing baseline"
    )

    plan = commands.add_parser(
        "session-plan", parents=[common], help="write study/sessions/<participant>.json"
    )
    plan.add_argument("participant")
    plan.add_argument("--partner", required=True, help="whose scene is condition B")
    plan.add_argument("--order", required=True, choices=ORDERS, help="the conditions in order")

    orders = commands.add_parser("orders", parents=[common], help="write study/orders.csv")
    orders.add_argument("--n", type=int, default=18, help="slots, a multiple of 6 (default: 18)")
    orders.add_argument("--seed", type=int, required=True, help="for the shuffle; keep it")

    hashes = commands.add_parser(
        "hashes", parents=[common], help="record hashes of scenes made before them"
    )
    hashes.add_argument("scene_ids", nargs="*", help="default: every finished scene without them")

    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
        if args.command == "baseline":
            return _baseline(args, config)
        if args.command == "session-plan":
            path = write_plan(config.study_dir, make_plan(args.participant, args.partner, args.order))
            print(f"wrote {path}")
            print(path.read_text(encoding="utf-8"), end="")
            return 0
        if args.command == "orders":
            path = config.study_dir / "orders.csv"
            slots = write_orders(path, args.n, args.seed)
            counts = ", ".join(f"{o} {n}" for o, n in sorted(Counter(slots).items()))
            print(f"wrote {path}: {len(slots)} slots ({counts}), seed {args.seed}")
            return 0
        return _hashes(args.scene_ids, config.out_dir)
    except (ConfigError, PlacesError, SessionError, StudyError, SceneFrozen) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


def _baseline(args: argparse.Namespace, config) -> int:
    place = PLACES.get(args.place)
    client = None
    if args.sky_mode == "panorama":
        client = SlurmImageGenClient(config.image_gen)
        # Without the connection it would only fall back, and be frozen so.
        status = client.status()
        if not status.connected:
            raise StudyError(f"{status.error} (or use --sky-mode procedural)")
    outcome = make_baseline(
        config.out_dir, place, client,
        sky_mode=args.sky_mode,
        allow_candidates=config.places.allow_candidates,
        allow_overwrite=args.force or config.allow_overwrite,
    )
    result = outcome.status if outcome.error is None else f"{outcome.status}: {outcome.error}"
    print(f"{BASELINE_ID}: {result}. Place {place.id} ({place.status}), every trait 0.5.")
    return 0 if outcome.status == "ok" else 1


def _hashes(scene_ids: list[str], out_dir: Path) -> int:
    manifest = read_manifest(out_dir)
    if not scene_ids:
        scene_ids = [
            s for s, e in manifest.items() if is_frozen(e) and "spec_sha256" not in e
        ]
    failed = False
    for scene_id in scene_ids:
        try:
            entry = record_hashes(out_dir, scene_id)
        except (OSError, ValueError) as exc:
            print(f"{scene_id}: {exc}", file=sys.stderr)
            failed = True
            continue
        print(f"{scene_id}: spec {entry['spec_sha256']}, sky {entry['sky_sha256']}")
    if not scene_ids:
        print("every finished scene has its hashes")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
