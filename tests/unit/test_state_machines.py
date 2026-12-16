import pytest

from automl_forge.common.enums import (
    JOB_TRANSITIONS,
    MODEL_RUN_TRANSITIONS,
    STAGE_TRANSITIONS,
    JobStatus,
    ModelRunStatus,
    StageName,
    StageStatus,
    check_transition,
)
from automl_forge.common.errors import InvalidStateTransition


def test_ten_stages_in_order():
    assert [s.value for s in StageName] == [
        "load", "profile", "clean", "split", "preprocess",
        "train", "compare", "explain", "report", "package",
    ]  # fmt: skip


@pytest.mark.parametrize(
    ("table", "cur", "new"),
    [
        (JOB_TRANSITIONS, JobStatus.QUEUED, JobStatus.RUNNING),
        (JOB_TRANSITIONS, JobStatus.QUEUED, JobStatus.CANCELLED),
        (JOB_TRANSITIONS, JobStatus.RUNNING, JobStatus.PARTIAL_SUCCESS),
        (STAGE_TRANSITIONS, StageStatus.PENDING, StageStatus.SKIPPED),
        (STAGE_TRANSITIONS, StageStatus.RUNNING, StageStatus.FAILED),
        (MODEL_RUN_TRANSITIONS, ModelRunStatus.RUNNING, ModelRunStatus.CANCELLED),
    ],
)
def test_legal(table, cur, new):
    check_transition(table, cur, new)


@pytest.mark.parametrize(
    ("table", "cur", "new"),
    [
        (JOB_TRANSITIONS, JobStatus.QUEUED, JobStatus.SUCCEEDED),
        (JOB_TRANSITIONS, JobStatus.SUCCEEDED, JobStatus.RUNNING),
        (JOB_TRANSITIONS, JobStatus.CANCELLED, JobStatus.RUNNING),
        (STAGE_TRANSITIONS, StageStatus.PENDING, StageStatus.SUCCEEDED),
        (STAGE_TRANSITIONS, StageStatus.SKIPPED, StageStatus.RUNNING),
        (MODEL_RUN_TRANSITIONS, ModelRunStatus.PENDING, ModelRunStatus.SUCCEEDED),
    ],
)
def test_illegal(table, cur, new):
    with pytest.raises(InvalidStateTransition):
        check_transition(table, cur, new)
