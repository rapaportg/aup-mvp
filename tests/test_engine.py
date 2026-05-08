"""
Property-based and unit tests for the protocol engine.
Uses Hypothesis for invariant testing (spec §10).
"""

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from aup.engine.claim import (
    ClaimProducer,
    ClaimValidationError,
    ClaimValidator,
    EpistemicMethod,
    Modality,
    ProvenanceSpec,
    Stability,
)
from aup.engine.dialog import DialogEngine, DialogMessageType, DialogPhase
from aup.storage.graph_store import GraphStore


# ── Fixtures ───────────────────────────────────────────────────────────────

@pytest.fixture
async def store(tmp_path):
    url = f"sqlite+aiosqlite:///{tmp_path}/test.db"
    s = GraphStore(url)
    await s.init()
    return s


# ── Claim validation invariants ────────────────────────────────────────────

validator = ClaimValidator()


@given(
    confidence=st.floats(min_value=1.001, max_value=100.0, allow_nan=False)
)
def test_confidence_out_of_range_rejected(confidence):
    """Protocol invariant: confidence must be in [0, 1]."""
    with pytest.raises(ClaimValidationError, match="confidence_point"):
        validator.validate(
            gloss="test",
            modality=Modality.ASSERTIVE,
            method=EpistemicMethod.STIPULATED,
            confidence_point=confidence,
            stability=Stability.ROBUST,
            provenance=ProvenanceSpec(
                method=EpistemicMethod.STIPULATED, stipulation_note="test"
            ),
        )


def test_inferred_claim_requires_inputs():
    """Inferred claims must reference input claims (structural honesty)."""
    with pytest.raises(ClaimValidationError, match="input_claim_id"):
        validator.validate(
            gloss="therefore X",
            modality=Modality.ASSERTIVE,
            method=EpistemicMethod.INFERRED_DEDUCTIVE,
            confidence_point=0.9,
            stability=Stability.ROBUST,
            provenance=ProvenanceSpec(method=EpistemicMethod.INFERRED_DEDUCTIVE),
        )


def test_method_mismatch_rejected():
    """Declared method must match provenance method."""
    with pytest.raises(ClaimValidationError, match="mismatch"):
        validator.validate(
            gloss="observed X",
            modality=Modality.ASSERTIVE,
            method=EpistemicMethod.OBSERVED,
            confidence_point=0.95,
            stability=Stability.ROBUST,
            provenance=ProvenanceSpec(
                method=EpistemicMethod.INFERRED_ABDUCTIVE,
                input_claim_ids=["c1"],
            ),
        )


def test_valid_tool_claim_passes():
    validator.validate(
        gloss="CPU is 18%",
        modality=Modality.ASSERTIVE,
        method=EpistemicMethod.RETRIEVED_FROM_TOOL,
        confidence_point=0.95,
        stability=Stability.ROBUST,
        provenance=ProvenanceSpec(
            method=EpistemicMethod.RETRIEVED_FROM_TOOL,
            tool_call_id="rvtools-001",
            source_description="RVTools export",
        ),
    )


# ── Storage invariants ─────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_storage_append_only(store):
    """The storage layer must reject UPDATE and DELETE operations."""
    from aup.storage.models import Claim
    async with store.session() as session:
        claim = await store.create_claim(
            session,
            principal_id="did:web:test",
            gloss="test claim",
            modality="assertive",
            epistemic_method="stipulated",
            confidence_point=0.9,
            stability="robust",
        )
        claim_id = claim.id

    # Attempt a direct ORM update — must raise
    with pytest.raises(RuntimeError, match="append-only"):
        async with store.session() as session:
            c = await store.get_claim(session, claim_id)
            c.gloss = "modified"   # triggers before_update listener


# ── Dialog engine ──────────────────────────────────────────────────────────

def test_dialog_probe_initiates_exchange():
    engine = DialogEngine()
    msg = engine.initiate_probe(
        from_principal_id="did:web:alice",
        to_principal_id="did:web:bob",
        concept_stubs=[{"term": "consolidation-candidate", "definition": "..."}],
    )
    assert msg.message_type == DialogMessageType.PROBE_REQUEST
    assert msg.exchange_id
    assert msg.from_principal_id == "did:web:alice"


def test_dialog_offer_requires_probe_phase():
    engine = DialogEngine()
    probe = engine.initiate_probe("did:web:alice", "did:web:bob", [])

    # Offer after probe: valid
    offer = engine.send_offer(probe.exchange_id, bundle_id="b1", grant_id="g1")
    assert offer.message_type == DialogMessageType.BUNDLE_OFFER

    # Second offer: invalid phase
    with pytest.raises(ValueError, match="phase"):
        engine.send_offer(probe.exchange_id, bundle_id="b2", grant_id="g2")
