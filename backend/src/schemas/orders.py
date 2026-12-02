from datetime import datetime
from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class OrderInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    stand_id: str = Field(min_length=1, max_length=32, pattern=r"^[A-Za-z0-9._-]+$")
    capacity: int = Field(ge=0, le=500)
    # Late-ballot recomputation: keep the prior run's confirmed seats occupied.
    carry_from_run_id: UUID | None = None
    reservation_key: str | None = Field(default=None, min_length=1, max_length=64,
                                        pattern=r"^[A-Za-z0-9._:-]+$")


class OrderItem(BaseModel):
    id: UUID
    run_id: UUID
    slot_index: int
    stand_id: str
    section: str
    sequence_no: int
    source_run_id: UUID | None
    reservation_key: str | None
    basis: dict[str, Any]
    created_by: UUID
    created_at: datetime
