"""Session plans: which three scenes a participant sees, and in which order.

    study/sessions/P01.json

    {"participant": "P01", "partner": "P04", "order": "BAC",
     "environments": [
       {"label": "Environment 1", "condition": "B", "scene_id": "P04"},
       {"label": "Environment 2", "condition": "A", "scene_id": "P01"},
       {"label": "Environment 3", "condition": "C", "scene_id": "baseline"}]}

Each participant sees three environments, one per condition:

    A  their own scene          scene_id = the participant's id
    B  their partner's scene    scene_id = the partner's id
    C  the baseline             scene_id = "baseline", the same for everyone

The order is the conditions in the order they are seen, one of the six
permutations of ABC; the labels are what the participant is told. Plans are
hand-writable, and python -m scene_orchestrator.study session-plan writes
one. They are checked whenever they are read, so a mistyped plan fails with
the reason instead of sending a participant the wrong scene.

The scenes themselves stay one per participant (plus the baseline), built as
before; a plan only names them. GET /sessions/{participant} answers with the
plan and each scene's hashes from the manifest, so Unity knows which three
scenes to download and can check it got the frozen files.
"""

from __future__ import annotations

import csv
import io
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from .manifest import is_frozen
from .outputs import SCENE_ID_PATTERN, validate_scene_id, write_bytes_atomic, write_json

BASELINE_ID = "baseline"
CONDITIONS = "ABC"
# Every order of the three conditions.
ORDERS = ("ABC", "ACB", "BAC", "BCA", "CAB", "CBA")

Condition = Literal["A", "B", "C"]


class SessionError(ValueError):
    """A plan or order list can't be used or written. The message says why."""


class Environment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: str = Field(min_length=1)  # what the participant is told, e.g. "Environment 1"
    condition: Condition
    scene_id: str = Field(pattern=SCENE_ID_PATTERN)


class SessionPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    participant: str = Field(pattern=SCENE_ID_PATTERN)
    partner: str = Field(pattern=SCENE_ID_PATTERN)
    order: str  # the environments' conditions, in order
    environments: list[Environment]

    @model_validator(mode="after")
    def _one_scene_per_condition(self) -> SessionPlan:
        problems = []
        if BASELINE_ID in (self.participant, self.partner):
            problems.append(f"{BASELINE_ID!r} is the baseline scene, not a participant")
        if self.partner == self.participant:
            problems.append("the partner must be another participant")
        if self.order not in ORDERS:
            problems.append(f"order {self.order!r} is not one of {', '.join(ORDERS)}")
        if len(self.environments) != 3:
            problems.append(f"{len(self.environments)} environments, needs exactly 3")
        conditions = "".join(e.condition for e in self.environments)
        twice = sorted(c for c, n in Counter(conditions).items() if n > 1)
        if twice:
            problems.append(f"condition {', '.join(twice)} listed more than once")
        elif len(conditions) == 3 and conditions != self.order:
            problems.append(f"the environments are in order {conditions}, not {self.order}")
        wanted = {"A": self.participant, "B": self.partner, "C": BASELINE_ID}
        for env in self.environments:
            if env.scene_id != wanted[env.condition]:
                problems.append(
                    f"{env.label}: condition {env.condition} is scene "
                    f"{wanted[env.condition]!r}, not {env.scene_id!r}"
                )
        if problems:
            raise ValueError("; ".join(problems))
        return self

    @property
    def scene_ids(self) -> list[str]:
        return [env.scene_id for env in self.environments]


def make_plan(participant: str, partner: str, order: str) -> SessionPlan:
    """The plan for this order, labelled Environment 1..3."""
    scenes = {"A": participant, "B": partner, "C": BASELINE_ID}
    try:
        return SessionPlan(
            participant=participant,
            partner=partner,
            order=order,
            environments=[
                Environment(label=f"Environment {i}", condition=c, scene_id=scenes.get(c, ""))
                for i, c in enumerate(order, start=1)
            ],
        )
    except ValidationError as exc:
        raise SessionError(_reasons(exc)) from exc


def sessions_dir(study_dir: Path) -> Path:
    return Path(study_dir) / "sessions"


def plan_path(study_dir: Path, participant: str) -> Path:
    """study/sessions/<participant>.json; ValueError for an unusable id."""
    return sessions_dir(study_dir) / f"{validate_scene_id(participant)}.json"


def read_plan(study_dir: Path, participant: str) -> SessionPlan | None:
    """The participant's plan, checked; None when there is none."""
    path = plan_path(study_dir, participant)
    if not path.is_file():
        return None
    try:
        plan = SessionPlan.model_validate(json.loads(path.read_text(encoding="utf-8-sig")))
    except ValidationError as exc:
        raise SessionError(f"{path}: {_reasons(exc)}") from exc
    except (OSError, ValueError) as exc:
        raise SessionError(f"cannot read {path}: {exc}") from exc
    if plan.participant != participant:
        raise SessionError(f"{path} is the plan of {plan.participant!r}, not {participant!r}")
    return plan


def write_plan(study_dir: Path, plan: SessionPlan) -> Path:
    """Write a new plan. A participant's plan, once written, is never replaced."""
    path = plan_path(study_dir, plan.participant)
    if path.exists():
        raise SessionError(f"{path} already exists; a plan is never overwritten")
    write_json(path, plan.model_dump(mode="json"))
    return path


def unready_scenes(plan: SessionPlan, manifest: dict[str, Any]) -> list[str]:
    """Why each of the plan's scenes can't be served yet, one line per scene."""
    problems = []
    for scene_id in plan.scene_ids:
        entry = manifest.get(scene_id)
        if entry is None:
            problems.append(f"{scene_id} (not generated yet)")
        elif not is_frozen(entry):
            problems.append(f"{scene_id} (not finished: {entry.get('error', 'failed')})")
        elif "spec_sha256" not in entry:
            problems.append(
                f"{scene_id} (made before hashes were recorded; run "
                f"python -m scene_orchestrator.study hashes {scene_id})"
            )
    return problems


# -- orders ----------------------------------------------------------------


def balanced_orders(n: int, seed: int) -> list[str]:
    """n slots, each of the six orders n/6 times, shuffled with the seed."""
    if n <= 0 or n % len(ORDERS):
        raise SessionError(f"n must be a positive multiple of {len(ORDERS)}, not {n}")
    slots = [order for order in ORDERS for _ in range(n // len(ORDERS))]
    random.Random(seed).shuffle(slots)
    return slots


def write_orders(path: Path, n: int, seed: int) -> list[str]:
    """orders.csv: slot, order, participant (left empty, filled in by hand as
    participants take the slots). An existing list is never overwritten."""
    path = Path(path)
    if path.exists():
        raise SessionError(f"{path} already exists; the order list is never overwritten")
    slots = balanced_orders(n, seed)
    text = io.StringIO()
    writer = csv.writer(text, lineterminator="\n")
    writer.writerow(["slot", "order", "participant"])
    writer.writerows([i, order, ""] for i, order in enumerate(slots, start=1))
    write_bytes_atomic(path, text.getvalue().encode("utf-8"))
    return slots


def _reasons(exc: ValidationError) -> str:
    return "; ".join(
        (f"{'.'.join(map(str, e['loc']))}: " if e["loc"] else "")
        + e["msg"].removeprefix("Value error, ")
        for e in exc.errors()
    )
