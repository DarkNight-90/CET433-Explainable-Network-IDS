from typing import Annotated
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from backend.cet433_api.features import UNSWFeatures

MAX_BATCH = 100
MAX_EXPLAIN = 32


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class FlowInput(Strict):
    flow_id: UUID
    features: UNSWFeatures


class Predict(Strict):
    model_id: UUID
    flow: FlowInput


class Batch(Strict):
    model_id: UUID
    flows: Annotated[list[FlowInput], Field(min_length=1, max_length=MAX_BATCH)]


class Explain(Predict):
    prediction_id: UUID
