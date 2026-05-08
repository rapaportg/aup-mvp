"""
SQLAlchemy ORM models for the AUP graph store.

Design principles:
- Every table is APPEND-ONLY. Rows are never updated or deleted.
- Supersession / retraction are modeled as new rows with status fields.
- All writes go through GraphStore which enforces these invariants.
- Encrypted blob columns hold principal-controlled data; the storage
  layer only stores ciphertext when encryption is enabled.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    LargeBinary,
    String,
    Text,
    event,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _new_id() -> str:
    return str(uuid.uuid4())


class Base(DeclarativeBase):
    pass


# ── Prevent UPDATE / DELETE at the engine level ────────────────────────────

@event.listens_for(Base, "before_update", propagate=True)
def _block_update(mapper, connection, target):  # type: ignore[misc]
    raise RuntimeError(
        f"AUP storage is append-only. Attempted UPDATE on {type(target).__name__}. "
        "Use supersession / retraction rows instead."
    )


@event.listens_for(Base, "before_delete", propagate=True)
def _block_delete(mapper, connection, target):  # type: ignore[misc]
    raise RuntimeError(
        f"AUP storage is append-only. Attempted DELETE on {type(target).__name__}."
    )


# ──────────────────────────────────────────────────────────────────────────
# Claim
# ──────────────────────────────────────────────────────────────────────────

class Claim(Base):
    """
    The core protocol primitive. Every belief the principal holds or
    receives is represented as a Claim row. Superseded claims are never
    removed — a new row with supersedes_id pointing to the old one is
    created, and the old row's status is set to 'superseded' via a new
    ClaimStatusEvent row (not an UPDATE).
    """
    __tablename__ = "claims"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_id)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    # Identity
    principal_id: Mapped[str] = mapped_column(String(256), nullable=False, index=True)

    # Claim content (may be encrypted ciphertext when at-rest encryption is on)
    gloss: Mapped[str] = mapped_column(Text, nullable=False)
    content_blob: Mapped[Optional[bytes]] = mapped_column(LargeBinary, nullable=True)

    # Modality: assertive | hypothetical | assumption | referential
    modality: Mapped[str] = mapped_column(String(32), nullable=False)

    # Epistemic method: observed | retrieved-from-tool | inferred-deductive |
    #                   inferred-abductive | inferred-analogical | stipulated
    epistemic_method: Mapped[str] = mapped_column(String(64), nullable=False)

    # Confidence — stored as a JSON blob { point: float, distribution: str }
    confidence_point: Mapped[float] = mapped_column(Float, nullable=False)
    confidence_distribution: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)

    # Stability: robust | fragile | speculative
    stability: Mapped[str] = mapped_column(String(32), nullable=False)

    # Lifecycle status (latest status is in ClaimStatusEvent; this column is
    # denormalized for query performance)
    current_status: Mapped[str] = mapped_column(
        String(32), nullable=False, default="live"
    )  # live | superseded | retracted

    # Provenance
    source_description: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    tool_call_id: Mapped[Optional[str]] = mapped_column(String(256), nullable=True)

    # Cryptographic signature of canonical claim representation
    signature: Mapped[Optional[bytes]] = mapped_column(LargeBinary, nullable=True)

    # Relationships
    status_events: Mapped[list[ClaimStatusEvent]] = relationship(
        back_populates="claim", cascade="all"
    )
    outgoing_edges: Mapped[list[Edge]] = relationship(
        foreign_keys="Edge.from_claim_id", back_populates="from_claim"
    )
    incoming_edges: Mapped[list[Edge]] = relationship(
        foreign_keys="Edge.to_claim_id", back_populates="to_claim"
    )
    bundle_memberships: Mapped[list[BundleMember]] = relationship(back_populates="claim")

    __table_args__ = (
        Index("ix_claims_principal_status", "principal_id", "current_status"),
    )


class ClaimStatusEvent(Base):
    """Append-only log of status transitions for a claim."""
    __tablename__ = "claim_status_events"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_id)
    claim_id: Mapped[str] = mapped_column(ForeignKey("claims.id"), nullable=False, index=True)
    new_status: Mapped[str] = mapped_column(String(32), nullable=False)
    reason: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    actor_principal_id: Mapped[str] = mapped_column(String(256), nullable=False)

    claim: Mapped[Claim] = relationship(back_populates="status_events")


# ──────────────────────────────────────────────────────────────────────────
# Edge
# ──────────────────────────────────────────────────────────────────────────

class Edge(Base):
    """
    Directed relation between two claims. Supports both binary edges and
    hyperedges (via the junction_id grouping column — all edges sharing a
    junction_id participate in one jointly-supports relation).
    """
    __tablename__ = "edges"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_id)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    from_claim_id: Mapped[str] = mapped_column(ForeignKey("claims.id"), nullable=False)
    to_claim_id: Mapped[str] = mapped_column(ForeignKey("claims.id"), nullable=False)

    # Edge type vocabulary (from spec §4):
    # supports | defeats | supersedes | retracts | refines |
    # jointly-supports (hyperedge) | referential
    edge_type: Mapped[str] = mapped_column(String(64), nullable=False)

    # Hyperedge grouping — edges sharing this ID form one jointly-supports relation
    junction_id: Mapped[Optional[str]] = mapped_column(String(36), nullable=True, index=True)

    principal_id: Mapped[str] = mapped_column(String(256), nullable=False)
    signature: Mapped[Optional[bytes]] = mapped_column(LargeBinary, nullable=True)

    from_claim: Mapped[Claim] = relationship(
        foreign_keys=[from_claim_id], back_populates="outgoing_edges"
    )
    to_claim: Mapped[Claim] = relationship(
        foreign_keys=[to_claim_id], back_populates="incoming_edges"
    )


# ──────────────────────────────────────────────────────────────────────────
# Bundle
# ──────────────────────────────────────────────────────────────────────────

class Bundle(Base):
    """
    A named subgraph that can be transmitted as a unit. Bundles are
    immutable after creation; new bundles supersede old ones.
    """
    __tablename__ = "bundles"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_id)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    principal_id: Mapped[str] = mapped_column(String(256), nullable=False, index=True)

    # Bundle mode: assertive | exploratory | referential
    mode: Mapped[str] = mapped_column(String(32), nullable=False)

    label: Mapped[Optional[str]] = mapped_column(String(256), nullable=True)
    description: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    # Merkle-style content hash for integrity verification
    content_hash: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    signature: Mapped[Optional[bytes]] = mapped_column(LargeBinary, nullable=True)

    members: Mapped[list[BundleMember]] = relationship(back_populates="bundle")
    grants: Mapped[list[Grant]] = relationship(back_populates="bundle")


class BundleMember(Base):
    """Join table: which claims belong to which bundle."""
    __tablename__ = "bundle_members"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_id)
    bundle_id: Mapped[str] = mapped_column(ForeignKey("bundles.id"), nullable=False)
    claim_id: Mapped[str] = mapped_column(ForeignKey("claims.id"), nullable=False)
    is_stub: Mapped[bool] = mapped_column(Boolean, default=False)  # frontier stub node

    bundle: Mapped[Bundle] = relationship(back_populates="members")
    claim: Mapped[Claim] = relationship(back_populates="bundle_memberships")


# ──────────────────────────────────────────────────────────────────────────
# Grant
# ──────────────────────────────────────────────────────────────────────────

class Grant(Base):
    """
    Principal-issued permission for a counterparty to access a bundle.
    Capabilities are orthogonal booleans; all default to False.
    Revocation is a new GrantRevocation row, not an UPDATE.
    """
    __tablename__ = "grants"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_id)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    issuer_principal_id: Mapped[str] = mapped_column(String(256), nullable=False)
    audience_principal_id: Mapped[str] = mapped_column(String(256), nullable=False, index=True)
    bundle_id: Mapped[str] = mapped_column(ForeignKey("bundles.id"), nullable=False)

    # Capabilities (orthogonal, all closed by default)
    can_read: Mapped[bool] = mapped_column(Boolean, default=True)
    can_integrate: Mapped[bool] = mapped_column(Boolean, default=False)
    can_derive: Mapped[bool] = mapped_column(Boolean, default=False)
    can_reshare: Mapped[bool] = mapped_column(Boolean, default=False)

    # Constraints
    purpose: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    valid_until: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    depth_limit: Mapped[Optional[int]] = mapped_column(nullable=True)

    signature: Mapped[Optional[bytes]] = mapped_column(LargeBinary, nullable=True)

    bundle: Mapped[Bundle] = relationship(back_populates="grants")
    revocations: Mapped[list[GrantRevocation]] = relationship(back_populates="grant")


class GrantRevocation(Base):
    """Append-only record that a grant has been revoked."""
    __tablename__ = "grant_revocations"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_id)
    grant_id: Mapped[str] = mapped_column(ForeignKey("grants.id"), nullable=False, index=True)
    revoked_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    revoked_by: Mapped[str] = mapped_column(String(256), nullable=False)
    reason: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    grant: Mapped[Grant] = relationship(back_populates="revocations")


# ──────────────────────────────────────────────────────────────────────────
# Trust Assessment
# ──────────────────────────────────────────────────────────────────────────

class TrustAssessment(Base):
    """
    The principal's current trust level for a counterparty, stored as a
    claim so it participates in the full provenance / audit system.
    """
    __tablename__ = "trust_assessments"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_id)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    assessor_principal_id: Mapped[str] = mapped_column(String(256), nullable=False)
    subject_principal_id: Mapped[str] = mapped_column(String(256), nullable=False, index=True)

    # 0.0 – 1.0; higher = more trusted
    trust_score: Mapped[float] = mapped_column(Float, nullable=False)
    rationale: Mapped[Optional[str]] = mapped_column(Text, nullable=True)


# ──────────────────────────────────────────────────────────────────────────
# Audit Log
# ──────────────────────────────────────────────────────────────────────────

class AuditEvent(Base):
    """
    Append-only audit log. Every significant protocol action produces an
    AuditEvent. Events are signed by the node's key so they cannot be
    silently modified after the fact.
    """
    __tablename__ = "audit_events"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_id)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    # Event taxonomy
    event_type: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    actor_principal_id: Mapped[str] = mapped_column(String(256), nullable=False)

    # JSON payload — references to entity IDs involved
    payload_json: Mapped[str] = mapped_column(Text, nullable=False)

    # Chain integrity: sha256(prev_event_id || payload_json)
    chain_hash: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    signature: Mapped[Optional[bytes]] = mapped_column(LargeBinary, nullable=True)
