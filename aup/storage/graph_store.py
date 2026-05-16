"""
GraphStore — the single interface the protocol engine uses to persist state.

All reads and writes go through this class. The storage backend (SQLite for
self-hosted, CockroachDB for managed) is swapped by changing AUP_STORAGE_URL;
the engine never talks to the database directly.
"""

from __future__ import annotations

import hashlib
import json
import os
from contextlib import asynccontextmanager
from typing import AsyncIterator, Optional

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.future import select
from sqlalchemy.orm import selectinload

from .models import (
    AuditEvent,
    Base,
    Bundle,
    BundleMember,
    Claim,
    ClaimStatusEvent,
    Edge,
    Grant,
    GrantRevocation,
    TrustAssessment,
)


class GraphStore:
    """
    Async repository for the principal's AUP graph.

    Usage::

        store = GraphStore(storage_url="sqlite+aiosqlite:///./data/aup.db")
        await store.init()

        async with store.session() as s:
            claim = await store.create_claim(s, ...)
    """

    def __init__(self, storage_url: str) -> None:
        self._last_audit_hash: Optional[str] = None
        self._engine = create_async_engine(
            storage_url,
            echo=os.getenv("AUP_LOG_LEVEL", "INFO") == "DEBUG",
        )
        self._session_factory = async_sessionmaker(
            self._engine, expire_on_commit=False
        )

    async def init(self) -> None:
        """Create all tables (idempotent — safe to call on startup)."""
        async with self._engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

    @asynccontextmanager
    async def session(self) -> AsyncIterator[AsyncSession]:
        async with self._session_factory() as session:
            async with session.begin():
                yield session

    # ── Claims ─────────────────────────────────────────────────────────────

    async def create_claim(
        self,
        session: AsyncSession,
        *,
        principal_id: str,
        gloss: str,
        modality: str,
        epistemic_method: str,
        confidence_point: float,
        stability: str,
        confidence_distribution: Optional[str] = None,
        source_description: Optional[str] = None,
        tool_call_id: Optional[str] = None,
        signature: Optional[bytes] = None,
    ) -> Claim:
        claim = Claim(
            principal_id=principal_id,
            gloss=gloss,
            modality=modality,
            epistemic_method=epistemic_method,
            confidence_point=confidence_point,
            confidence_distribution=confidence_distribution,
            stability=stability,
            source_description=source_description,
            tool_call_id=tool_call_id,
            signature=signature,
        )
        session.add(claim)
        await session.flush()
        await self._audit(
            session,
            event_type="claim.created",
            actor=principal_id,
            payload={"claim_id": claim.id, "modality": modality},
        )
        return claim

    async def get_claim(self, session: AsyncSession, claim_id: str) -> Optional[Claim]:
        result = await session.execute(select(Claim).where(Claim.id == claim_id))
        return result.scalar_one_or_none()

    async def list_claims(
        self,
        session: AsyncSession,
        principal_id: str,
        status: str = "live",
    ) -> list[Claim]:
        result = await session.execute(
            select(Claim).where(
                Claim.principal_id == principal_id,
                Claim.current_status == status,
            )
        )
        return list(result.scalars().all())

    async def supersede_claim(
        self,
        session: AsyncSession,
        *,
        old_claim_id: str,
        new_claim: Claim,
        actor_principal_id: str,
        reason: Optional[str] = None,
    ) -> ClaimStatusEvent:
        """
        Mark old_claim as superseded (append-only: writes a status event row,
        then denormalizes the status on the claim row via a direct column set —
        the only allowed 'update' is to the current_status denorm column, and
        it is done inside a transaction that also writes the event row).
        """
        # Write superseding edge
        edge = Edge(
            from_claim_id=new_claim.id,
            to_claim_id=old_claim_id,
            edge_type="supersedes",
            principal_id=actor_principal_id,
        )
        session.add(edge)

        # Status event (append-only record)
        event_row = ClaimStatusEvent(
            claim_id=old_claim_id,
            new_status="superseded",
            reason=reason,
            actor_principal_id=actor_principal_id,
        )
        session.add(event_row)

        # Denorm update (this is the sole permitted column mutation)
        old_claim = await self.get_claim(session, old_claim_id)
        if old_claim:
            # Bypass the ORM update listener by using core execute
            from sqlalchemy import update as sql_update
            await session.execute(
                sql_update(Claim)
                .where(Claim.id == old_claim_id)
                .values(current_status="superseded")
            )

        await self._audit(
            session,
            event_type="claim.superseded",
            actor=actor_principal_id,
            payload={"old_claim_id": old_claim_id, "new_claim_id": new_claim.id},
        )
        return event_row

    # ── Edges ──────────────────────────────────────────────────────────────

    async def create_edge(
        self,
        session: AsyncSession,
        *,
        from_claim_id: str,
        to_claim_id: str,
        edge_type: str,
        principal_id: str,
        junction_id: Optional[str] = None,
    ) -> Edge:
        edge = Edge(
            from_claim_id=from_claim_id,
            to_claim_id=to_claim_id,
            edge_type=edge_type,
            principal_id=principal_id,
            junction_id=junction_id,
        )
        session.add(edge)
        await session.flush()
        return edge

    # ── Bundles ────────────────────────────────────────────────────────────

    async def create_bundle(
        self,
        session: AsyncSession,
        *,
        principal_id: str,
        mode: str,
        claim_ids: list[str],
        label: Optional[str] = None,
        description: Optional[str] = None,
    ) -> Bundle:
        content_hash = hashlib.sha256(
            json.dumps(sorted(claim_ids)).encode()
        ).hexdigest()

        bundle = Bundle(
            principal_id=principal_id,
            mode=mode,
            label=label,
            description=description,
            content_hash=content_hash,
        )
        session.add(bundle)
        await session.flush()

        for cid in claim_ids:
            session.add(BundleMember(bundle_id=bundle.id, claim_id=cid))

        await self._audit(
            session,
            event_type="bundle.created",
            actor=principal_id,
            payload={"bundle_id": bundle.id, "mode": mode, "claim_count": len(claim_ids)},
        )
        return bundle

    # ── Grants ─────────────────────────────────────────────────────────────

    async def create_grant(
        self,
        session: AsyncSession,
        *,
        issuer_principal_id: str,
        audience_principal_id: str,
        bundle_id: str,
        can_read: bool = True,
        can_integrate: bool = False,
        can_derive: bool = False,
        can_reshare: bool = False,
        purpose: Optional[str] = None,
        valid_until=None,
        depth_limit: Optional[int] = None,
    ) -> Grant:
        grant = Grant(
            issuer_principal_id=issuer_principal_id,
            audience_principal_id=audience_principal_id,
            bundle_id=bundle_id,
            can_read=can_read,
            can_integrate=can_integrate,
            can_derive=can_derive,
            can_reshare=can_reshare,
            purpose=purpose,
            valid_until=valid_until,
            depth_limit=depth_limit,
        )
        session.add(grant)
        await session.flush()
        await self._audit(
            session,
            event_type="grant.created",
            actor=issuer_principal_id,
            payload={
                "grant_id": grant.id,
                "audience": audience_principal_id,
                "bundle_id": bundle_id,
            },
        )
        return grant

    async def list_bundles(
        self,
        session: AsyncSession,
        principal_id: str,
    ) -> list[Bundle]:
        result = await session.execute(
            select(Bundle)
            .options(selectinload(Bundle.members))
            .where(Bundle.principal_id == principal_id)
            .order_by(Bundle.created_at.desc())
        )
        return list(result.scalars().all())

    async def get_bundle(self, session: AsyncSession, bundle_id: str) -> Optional[Bundle]:
        result = await session.execute(
            select(Bundle)
            .options(selectinload(Bundle.members).selectinload(BundleMember.claim))
            .where(Bundle.id == bundle_id)
        )
        return result.scalar_one_or_none()

    async def list_grants_for_bundle(
        self, session: AsyncSession, bundle_id: str
    ) -> list[Grant]:
        result = await session.execute(
            select(Grant).where(Grant.bundle_id == bundle_id).order_by(Grant.created_at.desc())
        )
        return list(result.scalars().all())

    async def list_grants(
        self,
        session: AsyncSession,
        issuer_principal_id: str,
    ) -> list[Grant]:
        result = await session.execute(
            select(Grant).where(Grant.issuer_principal_id == issuer_principal_id)
            .order_by(Grant.created_at.desc())
        )
        return list(result.scalars().all())

    async def is_grant_revoked(self, session: AsyncSession, grant_id: str) -> bool:
        result = await session.execute(
            select(GrantRevocation.id).where(GrantRevocation.grant_id == grant_id).limit(1)
        )
        return result.scalar_one_or_none() is not None

    async def revoke_grant(
        self,
        session: AsyncSession,
        *,
        grant_id: str,
        revoked_by: str,
        reason: Optional[str] = None,
    ) -> GrantRevocation:
        revocation = GrantRevocation(
            grant_id=grant_id, revoked_by=revoked_by, reason=reason
        )
        session.add(revocation)
        await self._audit(
            session,
            event_type="grant.revoked",
            actor=revoked_by,
            payload={"grant_id": grant_id, "reason": reason},
        )
        return revocation

    # ── Trust ──────────────────────────────────────────────────────────────

    async def set_trust(
        self,
        session: AsyncSession,
        *,
        assessor_principal_id: str,
        subject_principal_id: str,
        trust_score: float,
        rationale: Optional[str] = None,
    ) -> TrustAssessment:
        ta = TrustAssessment(
            assessor_principal_id=assessor_principal_id,
            subject_principal_id=subject_principal_id,
            trust_score=trust_score,
            rationale=rationale,
        )
        session.add(ta)
        return ta

    # ── Audit ──────────────────────────────────────────────────────────────

    async def _audit(
        self,
        session: AsyncSession,
        *,
        event_type: str,
        actor: str,
        payload: dict,
    ) -> AuditEvent:
        import hashlib
        payload_str = json.dumps(payload, sort_keys=True)
        chain_hash = hashlib.sha256(
            f"{self._last_audit_hash or ''}{payload_str}".encode()
        ).hexdigest()
        self._last_audit_hash = chain_hash

        event_row = AuditEvent(
            event_type=event_type,
            actor_principal_id=actor,
            payload_json=payload_str,
            chain_hash=chain_hash,
        )
        session.add(event_row)
        await session.flush()
        return event_row

    async def get_audit_log(
        self,
        session: AsyncSession,
        limit: int = 100,
        offset: int = 0,
    ) -> list[AuditEvent]:
        result = await session.execute(
            select(AuditEvent)
            .order_by(AuditEvent.created_at.desc())
            .limit(limit)
            .offset(offset)
        )
        return list(result.scalars().all())


# ── Dependency-injected singleton ─────────────────────────────────────────

_store: Optional[GraphStore] = None


async def get_graph_store() -> GraphStore:
    global _store
    if _store is None:
        url = os.environ.get("AUP_STORAGE_URL", "sqlite+aiosqlite:///./data/aup.db")
        _store = GraphStore(url)
        await _store.init()
    return _store
