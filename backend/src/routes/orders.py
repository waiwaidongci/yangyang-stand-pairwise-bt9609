from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, Query

from src.cache import write_allowed
from src.enums import Role
from src.errors import Problem
from src.security import current_user, require
from src.schemas.orders import OrderInput
from src.services import orders


router = APIRouter(prefix="/runs/{run_id}/repair-orders", tags=["Repair-bench orders"])


@router.post("", status_code=201)
def book(
    run_id: UUID,
    data: OrderInput,
    user=Depends(require(Role.ANALYST)),
):
    if not write_allowed(f"book:{user['id']}", 20):
        raise Problem(429, "order_limited", "Booking quota reached.")
    return orders.book(run_id, data, user["id"])


@router.get("")
def ledger(
    run_id: UUID,
    capacity: Annotated[int, Query(ge=0, le=500)] = 5,
    _user=Depends(current_user),
):
    return orders.ledger(run_id, capacity)
