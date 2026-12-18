"""Registers the work pool and the `automl-flow` deployment, then (in the worker container)
`prefect worker start` picks up runs from that pool:

    python -m automl_forge.orchestration.deploy
    prefect worker start --pool automl-pool --type process

Idempotent: running it again updates the deployment. The code is loaded from the installed source
tree, so there is no image to build or push per deployment.
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Any, cast

from prefect.client.orchestration import get_client
from prefect.client.schemas.actions import WorkPoolCreate
from prefect.exceptions import ObjectNotFound

from automl_forge.orchestration.flows import automl_flow

POOL = os.environ.get("PREFECT_WORK_POOL", "automl-pool")
DEPLOYMENT = os.environ.get("PREFECT_DEPLOYMENT_NAME", "automl-flow/default").split("/")[-1]
SRC = Path(__file__).resolve().parents[2]  # the folder that contains `automl_forge`
ENTRYPOINT = "automl_forge/orchestration/flows.py:automl_flow"


async def ensure_pool() -> None:
    async with get_client() as client:
        try:
            await client.read_work_pool(POOL)
        except ObjectNotFound:
            await client.create_work_pool(WorkPoolCreate(name=POOL, type="process"))


def deploy() -> str:
    asyncio.run(ensure_pool())
    # typed as `value | Coroutine`; from sync code it is the value
    flow = cast(Any, automl_flow.from_source(source=str(SRC), entrypoint=ENTRYPOINT))
    return str(flow.deploy(name=DEPLOYMENT, work_pool_name=POOL, build=False, push=False))


if __name__ == "__main__":
    print(f"deployment {deploy()} on pool {POOL}")
