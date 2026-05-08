"""
Protocol engine — Audit logger.

Wraps structlog for structured output and writes AuditEvent rows to the
graph store. Chain hashing (sha256 of prev_hash || payload) provides
tamper-evidence for the log sequence.
"""

from __future__ import annotations

import hashlib
import json
from typing import Optional

import structlog
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.future import select

from ..storage.models import AuditEvent

log = structlog.get_logger(__name__)


class AuditLogger:
    def __init__(self, principal_id: str) -> None:
        self._principal_id = principal_id
        self._last_hash: Optional[str] = None

    async def log_event(
        self,
        session: AsyncSession,
        *,
        event_type: str,
        payload: dict,
        actor: Optional[str] = None,
    ) -> AuditEvent:
        payload_str = json.dumps(payload, sort_keys=True)
        chain_hash = hashlib.sha256(
            f"{self._last_hash or ''}{payload_str}".encode()
        ).hexdigest()
        self._last_hash = chain_hash

        event_row = AuditEvent(
            event_type=event_type,
            actor_principal_id=actor or self._principal_id,
            payload_json=payload_str,
            chain_hash=chain_hash,
        )
        session.add(event_row)
        await session.flush()

        log.info(
            "audit_event",
            event_type=event_type,
            actor=actor or self._principal_id,
            chain_hash=chain_hash[:12],
        )
        return event_row

    async def verify_chain(self, session: AsyncSession) -> bool:
        """Walk the audit log and verify chain hashes are consistent."""
        result = await session.execute(
            select(AuditEvent).order_by(AuditEvent.created_at.asc())
        )
        events = list(result.scalars().all())

        prev_hash: Optional[str] = None
        for event in events:
            expected = hashlib.sha256(
                f"{prev_hash or ''}{event.payload_json}".encode()
            ).hexdigest()
            if event.chain_hash and event.chain_hash != expected:
                log.error(
                    "audit_chain_broken",
                    event_id=event.id,
                    expected=expected[:12],
                    got=(event.chain_hash or "")[:12],
                )
                return False
            prev_hash = event.chain_hash
        return True
