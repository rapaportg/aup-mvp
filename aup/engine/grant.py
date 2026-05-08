"""
Protocol engine — Grant evaluation and constraint enforcement.

When a counterparty presents a grant and requests a capability (integrate,
derive, re-share), GrantEvaluator checks:
  1. The grant is valid (not expired, not revoked)
  2. The requested capability is enabled
  3. All constraints are satisfied (purpose, depth)
  4. Org-policy constraints (if a policy layer is active) further tighten

Constraint composition is monotonically tightening: combining a principal
grant with org-policy constraints can only make access more restrictive.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional

from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.future import select

from ..storage.models import Grant, GrantRevocation


@dataclass
class GrantCapabilityRequest:
    grant_id: str
    requested_capability: str   # "read" | "integrate" | "derive" | "reshare"
    purpose: Optional[str] = None
    depth: Optional[int] = None


@dataclass
class GrantEvaluationResult:
    allowed: bool
    reason: str


class GrantEvaluationError(Exception):
    pass


class GrantEvaluator:
    """
    Evaluates whether a grant permits a requested capability.

    Injected into the protocol engine; also used by the org_policy layer
    to tighten constraints before the engine sees them.
    """

    async def evaluate(
        self,
        session: AsyncSession,
        request: GrantCapabilityRequest,
        org_policy_constraints: Optional[dict] = None,
    ) -> GrantEvaluationResult:
        grant = await self._load_grant(session, request.grant_id)

        # Check revocation
        if await self._is_revoked(session, grant.id):
            return GrantEvaluationResult(allowed=False, reason="grant has been revoked")

        # Check expiry
        if grant.valid_until and grant.valid_until < datetime.now(timezone.utc):
            return GrantEvaluationResult(allowed=False, reason="grant has expired")

        # Check capability
        if not self._has_capability(grant, request.requested_capability):
            return GrantEvaluationResult(
                allowed=False,
                reason=f"grant does not enable capability '{request.requested_capability}'",
            )

        # Check purpose constraint
        if grant.purpose and request.purpose != grant.purpose:
            return GrantEvaluationResult(
                allowed=False,
                reason=f"purpose mismatch: grant requires '{grant.purpose}', got '{request.purpose}'",
            )

        # Check depth constraint
        if grant.depth_limit is not None and request.depth is not None:
            if request.depth > grant.depth_limit:
                return GrantEvaluationResult(
                    allowed=False,
                    reason=f"depth {request.depth} exceeds grant limit {grant.depth_limit}",
                )

        # Apply org-policy constraints (monotonic tightening)
        if org_policy_constraints:
            result = self._apply_org_constraints(request, org_policy_constraints)
            if not result.allowed:
                return result

        return GrantEvaluationResult(allowed=True, reason="grant valid and capability permitted")

    def _has_capability(self, grant: Grant, capability: str) -> bool:
        mapping = {
            "read": grant.can_read,
            "integrate": grant.can_integrate,
            "derive": grant.can_derive,
            "reshare": grant.can_reshare,
        }
        return mapping.get(capability, False)

    def _apply_org_constraints(
        self, request: GrantCapabilityRequest, constraints: dict
    ) -> GrantEvaluationResult:
        """
        Org-policy constraints can only tighten, never loosen, the grant.
        Supported constraint keys:
          allowed_purposes: list[str]
          max_depth: int
          blocked_capabilities: list[str]
        """
        if "blocked_capabilities" in constraints:
            if request.requested_capability in constraints["blocked_capabilities"]:
                return GrantEvaluationResult(
                    allowed=False,
                    reason=f"org policy blocks capability '{request.requested_capability}'",
                )

        if "allowed_purposes" in constraints and request.purpose:
            if request.purpose not in constraints["allowed_purposes"]:
                return GrantEvaluationResult(
                    allowed=False,
                    reason=f"org policy does not permit purpose '{request.purpose}'",
                )

        if "max_depth" in constraints and request.depth is not None:
            if request.depth > constraints["max_depth"]:
                return GrantEvaluationResult(
                    allowed=False,
                    reason=f"org policy max depth is {constraints['max_depth']}",
                )

        return GrantEvaluationResult(allowed=True, reason="org constraints satisfied")

    async def _load_grant(self, session: AsyncSession, grant_id: str) -> Grant:
        result = await session.execute(select(Grant).where(Grant.id == grant_id))
        grant = result.scalar_one_or_none()
        if grant is None:
            raise GrantEvaluationError(f"grant {grant_id} not found")
        return grant

    async def _is_revoked(self, session: AsyncSession, grant_id: str) -> bool:
        result = await session.execute(
            select(GrantRevocation).where(GrantRevocation.grant_id == grant_id).limit(1)
        )
        return result.scalar_one_or_none() is not None
