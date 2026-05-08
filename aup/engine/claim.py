"""
Protocol engine — Claim primitive.

Responsibilities:
- Validate claim structure on production (all required fields, closed enumerations)
- Validate that declared epistemic method is consistent with provenance chain
- Produce Claim rows via GraphStore (never writes to DB directly)

This module is pure logic — no DB calls, no network calls. The caller
provides the GraphStore session.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

from sqlalchemy.ext.asyncio import AsyncSession

from ..storage import GraphStore
from ..storage.models import Claim


# ── Closed enumerations (from spec §3) ────────────────────────────────────

class Modality(str, Enum):
    ASSERTIVE = "assertive"
    HYPOTHETICAL = "hypothetical"
    ASSUMPTION = "assumption"
    REFERENTIAL = "referential"


class EpistemicMethod(str, Enum):
    OBSERVED = "observed"
    RETRIEVED_FROM_TOOL = "retrieved-from-tool"
    INFERRED_DEDUCTIVE = "inferred-deductive"
    INFERRED_ABDUCTIVE = "inferred-abductive"
    INFERRED_ANALOGICAL = "inferred-analogical"
    STIPULATED = "stipulated"


class Stability(str, Enum):
    ROBUST = "robust"
    FRAGILE = "fragile"
    SPECULATIVE = "speculative"


# ── Provenance spec (what the caller declares about derivation) ────────────

@dataclass
class ProvenanceSpec:
    """
    The caller must supply provenance information that matches the
    declared epistemic method. The validator checks consistency.
    """
    method: EpistemicMethod

    # For OBSERVED / RETRIEVED_FROM_TOOL
    tool_call_id: Optional[str] = None
    source_description: Optional[str] = None

    # For INFERRED_* — IDs of input claims this claim was derived from
    input_claim_ids: list[str] = field(default_factory=list)

    # For STIPULATED — explicit declaration
    stipulation_note: Optional[str] = None


# ── Validation error ───────────────────────────────────────────────────────

class ClaimValidationError(ValueError):
    pass


# ── Validator ─────────────────────────────────────────────────────────────

class ClaimValidator:
    """
    Validates a proposed claim before it enters the graph.
    The protocol engine REFUSES to register claims whose declared
    method is inconsistent with the derivation chain (spec §2.3).
    """

    def validate(
        self,
        *,
        gloss: str,
        modality: Modality,
        method: EpistemicMethod,
        confidence_point: float,
        stability: Stability,
        provenance: ProvenanceSpec,
    ) -> None:
        self._check_required_fields(gloss, confidence_point)
        self._check_confidence_range(confidence_point)
        self._check_provenance_consistency(method, provenance)

    def _check_required_fields(self, gloss: str, confidence_point: float) -> None:
        if not gloss or not gloss.strip():
            raise ClaimValidationError("gloss must be a non-empty string")

    def _check_confidence_range(self, confidence_point: float) -> None:
        if not (0.0 <= confidence_point <= 1.0):
            raise ClaimValidationError(
                f"confidence_point must be in [0, 1], got {confidence_point}"
            )

    def _check_provenance_consistency(
        self, method: EpistemicMethod, provenance: ProvenanceSpec
    ) -> None:
        if method != provenance.method:
            raise ClaimValidationError(
                f"method mismatch: declared {method} but provenance says {provenance.method}"
            )

        if method in (EpistemicMethod.OBSERVED, EpistemicMethod.RETRIEVED_FROM_TOOL):
            if not provenance.tool_call_id and not provenance.source_description:
                raise ClaimValidationError(
                    f"method={method} requires tool_call_id or source_description in provenance"
                )

        if method in (
            EpistemicMethod.INFERRED_DEDUCTIVE,
            EpistemicMethod.INFERRED_ABDUCTIVE,
            EpistemicMethod.INFERRED_ANALOGICAL,
        ):
            if not provenance.input_claim_ids:
                raise ClaimValidationError(
                    f"method={method} requires at least one input_claim_id in provenance"
                )

        if method == EpistemicMethod.STIPULATED:
            if not provenance.stipulation_note:
                raise ClaimValidationError(
                    "method=stipulated requires a stipulation_note"
                )


# ── Producer ──────────────────────────────────────────────────────────────

class ClaimProducer:
    """
    Creates validated claims in the graph store.

    Example::

        producer = ClaimProducer(store, validator)
        async with store.session() as s:
            claim = await producer.produce(
                session=s,
                principal_id="did:web:example.org:alice",
                gloss="NCAR-ML avg CPU is 18% over 90 days",
                modality=Modality.ASSERTIVE,
                confidence_point=0.95,
                stability=Stability.ROBUST,
                provenance=ProvenanceSpec(
                    method=EpistemicMethod.RETRIEVED_FROM_TOOL,
                    tool_call_id="rvtools-export-2026-05-07",
                    source_description="RVTools export",
                ),
            )
    """

    def __init__(self, store: GraphStore, validator: Optional[ClaimValidator] = None) -> None:
        self._store = store
        self._validator = validator or ClaimValidator()

    async def produce(
        self,
        session: AsyncSession,
        *,
        principal_id: str,
        gloss: str,
        modality: Modality,
        confidence_point: float,
        stability: Stability,
        provenance: ProvenanceSpec,
        confidence_distribution: Optional[str] = None,
    ) -> Claim:
        self._validator.validate(
            gloss=gloss,
            modality=modality,
            method=provenance.method,
            confidence_point=confidence_point,
            stability=stability,
            provenance=provenance,
        )

        claim = await self._store.create_claim(
            session,
            principal_id=principal_id,
            gloss=gloss,
            modality=modality.value,
            epistemic_method=provenance.method.value,
            confidence_point=confidence_point,
            confidence_distribution=confidence_distribution,
            stability=stability.value,
            source_description=provenance.source_description,
            tool_call_id=provenance.tool_call_id,
        )

        # If this claim was derived, create provenance edges
        if provenance.input_claim_ids:
            import uuid
            junction_id = str(uuid.uuid4()) if len(provenance.input_claim_ids) > 1 else None
            for input_id in provenance.input_claim_ids:
                await self._store.create_edge(
                    session,
                    from_claim_id=input_id,
                    to_claim_id=claim.id,
                    edge_type="supports",
                    principal_id=principal_id,
                    junction_id=junction_id,
                )

        return claim
