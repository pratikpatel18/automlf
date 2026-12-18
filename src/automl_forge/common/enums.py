"""Single definition of statuses, stage names and state machines (DATABASE.md §3)."""

from enum import StrEnum
from typing import TypeVar

from automl_forge.common.errors import InvalidStateTransition


class TaskType(StrEnum):
    BINARY = "binary"
    MULTICLASS = "multiclass"
    REGRESSION = "regression"


class JobStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    PARTIAL_SUCCESS = "partial_success"
    FAILED = "failed"
    CANCELLED = "cancelled"


class StageStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    SKIPPED = "skipped"


class StageName(StrEnum):
    LOAD = "load"
    PROFILE = "profile"
    CLEAN = "clean"
    SPLIT = "split"
    PREPROCESS = "preprocess"
    TRAIN = "train"
    COMPARE = "compare"
    EXPLAIN = "explain"
    REPORT = "report"
    PACKAGE = "package"


STAGE_ORDER = [s.value for s in StageName]  # the 10 pipeline stages, in order


class ModelRunStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


class DecidedBy(StrEnum):
    USER = "user"
    AUTO = "auto"
    SYSTEM = "system"


J, S, M = JobStatus, StageStatus, ModelRunStatus

JOB_TRANSITIONS = {
    J.QUEUED: {J.RUNNING, J.CANCELLED},
    J.RUNNING: {J.SUCCEEDED, J.PARTIAL_SUCCESS, J.FAILED, J.CANCELLED},
    J.SUCCEEDED: set(),
    J.PARTIAL_SUCCESS: set(),
    J.FAILED: set(),
    J.CANCELLED: set(),
}
JOB_TERMINAL = {s for s, nxt in JOB_TRANSITIONS.items() if not nxt}
STAGE_TRANSITIONS = {
    S.PENDING: {S.RUNNING, S.SKIPPED},
    S.RUNNING: {S.SUCCEEDED, S.FAILED},
    S.SUCCEEDED: set(),
    S.FAILED: set(),
    S.SKIPPED: set(),
}
MODEL_RUN_TRANSITIONS = {
    M.PENDING: {M.RUNNING},
    M.RUNNING: {M.SUCCEEDED, M.FAILED, M.CANCELLED},
    M.SUCCEEDED: set(),
    M.FAILED: set(),
    M.CANCELLED: set(),
}


T = TypeVar("T", bound=StrEnum)


def check_transition(table: dict[T, set[T]], current: T, new: T) -> None:
    if new not in table[current]:
        raise InvalidStateTransition(f"Cannot go from '{current}' to '{new}'")
