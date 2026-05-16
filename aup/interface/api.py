"""
Principal Interface — FastAPI REST API.

Exposes the AUP node over HTTP. Two categories of routes:

  /principal/*   — human-facing: claims, bundles, grants, audit, keys
  /network/*     — inter-agent: message inbox, DID Document, health

The API is intentionally small for v0.1. A proper principal interface
would add a web UI (React) and push notifications; the API is the stable
contract that the UI and external agents both use.
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import structlog
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ..engine.claim import (
    ClaimProducer,
    ClaimValidationError,
    EpistemicMethod,
    Modality,
    ProvenanceSpec,
    Stability,
)
from ..engine.grant import GrantCapabilityRequest, GrantEvaluator
from ..network.did_web import DIDWebResolver, build_did_document
from ..network.signing import load_or_generate_signer
from ..network.transport import AUPTransport
from ..org_policy import OrgPolicyLayer
from ..runtime import AUPAgent
from ..storage import GraphStore, get_graph_store

log = structlog.get_logger(__name__)

PRINCIPAL_ID = os.environ.get("AUP_PRINCIPAL_ID", "did:web:localhost%3A8000")


# ── App lifespan ───────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    store = await get_graph_store()
    signer = load_or_generate_signer()
    resolver = DIDWebResolver()
    transport = AUPTransport(signer=signer, resolver=resolver)
    agent = AUPAgent(
        principal_id=PRINCIPAL_ID,
        store=store,
        transport=transport,
    )
    app.state.store = store
    app.state.signer = signer
    app.state.resolver = resolver
    app.state.transport = transport
    app.state.agent = agent
    app.state.org_policy = OrgPolicyLayer()
    log.info("aup_node.started", principal_id=PRINCIPAL_ID)
    yield
    log.info("aup_node.stopped")


app = FastAPI(
    title="AUP Node API",
    description="Agentic Understanding Protocol — Reference Implementation",
    version="0.1.0",
    lifespan=lifespan,
)

_STATIC_DIR = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=_STATIC_DIR), name="static")


@app.exception_handler(ClaimValidationError)
async def _claim_validation_handler(_request: Request, exc: ClaimValidationError):
    return JSONResponse(status_code=400, content={"detail": str(exc)})


@app.get("/", include_in_schema=False)
async def root():
    """Serve the test console UI."""
    return FileResponse(_STATIC_DIR / "index.html")


# ── Dependencies ───────────────────────────────────────────────────────────

async def get_store(request: Request) -> GraphStore:
    return request.app.state.store

async def get_agent(request: Request) -> AUPAgent:
    return request.app.state.agent


# ── Pydantic schemas ───────────────────────────────────────────────────────

class CreateClaimRequest(BaseModel):
    gloss: str
    modality: Modality
    epistemic_method: EpistemicMethod
    confidence_point: float = Field(ge=0.0, le=1.0)
    stability: Stability
    source_description: Optional[str] = None
    tool_call_id: Optional[str] = None
    input_claim_ids: list[str] = Field(default_factory=list)
    stipulation_note: Optional[str] = None


class CreateBundleRequest(BaseModel):
    mode: str = Field(pattern="^(assertive|exploratory|referential)$")
    claim_ids: list[str]
    label: Optional[str] = None
    description: Optional[str] = None


class CreateGrantRequest(BaseModel):
    audience_principal_id: str
    bundle_id: str
    can_read: bool = True
    can_integrate: bool = False
    can_derive: bool = False
    can_reshare: bool = False
    purpose: Optional[str] = None
    valid_until: Optional[str] = None   # ISO 8601
    depth_limit: Optional[int] = None


class InferClaimRequest(BaseModel):
    context: str
    input_claim_ids: list[str] = Field(default_factory=list)


class InitiateExchangeRequest(BaseModel):
    counterparty_id: str
    bundle_id: str
    grant_id: str
    concept_stubs: list[dict] = Field(default_factory=list)


class IncomingMessageRequest(BaseModel):
    model_config = {"extra": "allow"}  # preserve `_signature` and any future fields
    message_type: str
    from_principal_id: str
    to_principal_id: str
    exchange_id: str
    payload: dict = Field(default_factory=dict)
    created_at: str  # ISO 8601; included in signed canonical payload


# ── Health / identity ──────────────────────────────────────────────────────

@app.get("/health")
async def health():
    return {"status": "ok", "principal_id": PRINCIPAL_ID}


@app.get("/.well-known/did.json")
async def did_document(request: Request):
    """Serve this node's DID Document for did:web resolution."""
    signer = request.app.state.signer
    # Advertise /network so that the sender's transport (which appends /messages)
    # resolves to /network/messages on the receiver.
    aup_endpoint = f"http://{request.headers.get('host', 'localhost:8000')}/network"
    doc = build_did_document(
        principal_id=PRINCIPAL_ID,
        public_key_bytes=signer.public_key_bytes,
        aup_endpoint=aup_endpoint,
    )
    return JSONResponse(doc.to_dict())


# ── Claims ─────────────────────────────────────────────────────────────────

@app.post("/principal/claims")
async def create_claim(
    body: CreateClaimRequest,
    store: GraphStore = Depends(get_store),
):
    producer = ClaimProducer(store)
    async with store.session() as session:
        claim = await producer.produce(
            session,
            principal_id=PRINCIPAL_ID,
            gloss=body.gloss,
            modality=body.modality,
            confidence_point=body.confidence_point,
            stability=body.stability,
            provenance=ProvenanceSpec(
                method=body.epistemic_method,
                tool_call_id=body.tool_call_id,
                source_description=body.source_description,
                input_claim_ids=body.input_claim_ids,
                stipulation_note=body.stipulation_note,
            ),
        )
    return {"claim_id": claim.id, "status": "created"}


@app.get("/principal/claims")
async def list_claims(
    status: str = "live",
    store: GraphStore = Depends(get_store),
):
    async with store.session() as session:
        claims = await store.list_claims(session, principal_id=PRINCIPAL_ID, status=status)
    return [
        {
            "id": c.id,
            "gloss": c.gloss,
            "modality": c.modality,
            "epistemic_method": c.epistemic_method,
            "confidence_point": c.confidence_point,
            "stability": c.stability,
            "status": c.current_status,
            "created_at": c.created_at.isoformat(),
        }
        for c in claims
    ]


@app.get("/principal/claims/{claim_id}")
async def get_claim(claim_id: str, store: GraphStore = Depends(get_store)):
    async with store.session() as session:
        claim = await store.get_claim(session, claim_id)
    if claim is None:
        raise HTTPException(status_code=404, detail="Claim not found")
    return {
        "id": claim.id,
        "gloss": claim.gloss,
        "modality": claim.modality,
        "epistemic_method": claim.epistemic_method,
        "confidence_point": claim.confidence_point,
        "stability": claim.stability,
        "source_description": claim.source_description,
        "status": claim.current_status,
        "created_at": claim.created_at.isoformat(),
    }


# ── Bundles ────────────────────────────────────────────────────────────────

@app.post("/principal/bundles")
async def create_bundle(body: CreateBundleRequest, store: GraphStore = Depends(get_store)):
    async with store.session() as session:
        bundle = await store.create_bundle(
            session,
            principal_id=PRINCIPAL_ID,
            mode=body.mode,
            claim_ids=body.claim_ids,
            label=body.label,
            description=body.description,
        )
    return {"bundle_id": bundle.id, "content_hash": bundle.content_hash}


@app.get("/principal/bundles/{bundle_id}")
async def get_bundle(bundle_id: str, store: GraphStore = Depends(get_store)):
    async with store.session() as session:
        bundle = await store.get_bundle(session, bundle_id)
        if bundle is None:
            raise HTTPException(status_code=404, detail="Bundle not found")
        grants = await store.list_grants_for_bundle(session, bundle_id)
        grant_summaries = []
        for g in grants:
            revoked = await store.is_grant_revoked(session, g.id)
            grant_summaries.append({
                "id": g.id,
                "audience_principal_id": g.audience_principal_id,
                "purpose": g.purpose,
                "revoked": revoked,
            })
        members = []
        for m in bundle.members:
            c = m.claim
            members.append({
                "claim_id": c.id,
                "is_stub": m.is_stub,
                "gloss": c.gloss,
                "modality": c.modality,
                "epistemic_method": c.epistemic_method,
                "confidence_point": c.confidence_point,
                "stability": c.stability,
                "status": c.current_status,
                "source_description": c.source_description,
            })
        return {
            "id": bundle.id,
            "mode": bundle.mode,
            "label": bundle.label,
            "description": bundle.description,
            "content_hash": bundle.content_hash,
            "principal_id": bundle.principal_id,
            "created_at": bundle.created_at.isoformat(),
            "members": members,
            "grants": grant_summaries,
        }


@app.get("/principal/bundles")
async def list_bundles(store: GraphStore = Depends(get_store)):
    async with store.session() as session:
        bundles = await store.list_bundles(session, principal_id=PRINCIPAL_ID)
        return [
            {
                "id": b.id,
                "mode": b.mode,
                "label": b.label,
                "description": b.description,
                "content_hash": b.content_hash,
                "member_count": len(b.members),
                "created_at": b.created_at.isoformat(),
            }
            for b in bundles
        ]


# ── Grants ─────────────────────────────────────────────────────────────────

@app.post("/principal/grants")
async def create_grant(body: CreateGrantRequest, store: GraphStore = Depends(get_store)):
    from datetime import datetime, timezone
    if body.valid_until:
        # Python 3.10 fromisoformat doesn't handle trailing 'Z'; normalise first
        valid_until = datetime.fromisoformat(body.valid_until.replace("Z", "+00:00"))
    else:
        valid_until = None
    async with store.session() as session:
        grant = await store.create_grant(
            session,
            issuer_principal_id=PRINCIPAL_ID,
            audience_principal_id=body.audience_principal_id,
            bundle_id=body.bundle_id,
            can_read=body.can_read,
            can_integrate=body.can_integrate,
            can_derive=body.can_derive,
            can_reshare=body.can_reshare,
            purpose=body.purpose,
            valid_until=valid_until,
            depth_limit=body.depth_limit,
        )
    return {"grant_id": grant.id}


@app.get("/principal/grants")
async def list_grants(store: GraphStore = Depends(get_store)):
    async with store.session() as session:
        grants = await store.list_grants(session, issuer_principal_id=PRINCIPAL_ID)
        out = []
        for g in grants:
            revoked = await store.is_grant_revoked(session, g.id)
            out.append({
                "id": g.id,
                "audience_principal_id": g.audience_principal_id,
                "bundle_id": g.bundle_id,
                "can_read": g.can_read,
                "can_integrate": g.can_integrate,
                "can_derive": g.can_derive,
                "can_reshare": g.can_reshare,
                "purpose": g.purpose,
                "valid_until": g.valid_until.isoformat() if g.valid_until else None,
                "depth_limit": g.depth_limit,
                "revoked": revoked,
                "created_at": g.created_at.isoformat(),
            })
        return out


@app.delete("/principal/grants/{grant_id}")
async def revoke_grant(grant_id: str, store: GraphStore = Depends(get_store)):
    async with store.session() as session:
        await store.revoke_grant(session, grant_id=grant_id, revoked_by=PRINCIPAL_ID)
    return {"status": "revoked", "grant_id": grant_id}


# ── Audit ──────────────────────────────────────────────────────────────────

@app.get("/principal/audit")
async def get_audit_log(
    limit: int = 50,
    offset: int = 0,
    store: GraphStore = Depends(get_store),
):
    async with store.session() as session:
        events = await store.get_audit_log(session, limit=limit, offset=offset)
    return [
        {
            "id": e.id,
            "event_type": e.event_type,
            "actor": e.actor_principal_id,
            "payload": e.payload_json,
            "created_at": e.created_at.isoformat(),
            "chain_hash": e.chain_hash,
        }
        for e in events
    ]


# ── Inter-agent message inbox ──────────────────────────────────────────────

@app.post("/network/messages")
async def receive_message(
    body: IncomingMessageRequest,
    request: Request,
):
    """
    Endpoint counterparty agents POST messages to.
    Verifies signature, routes to the dialog engine.
    """
    transport: AUPTransport = request.app.state.transport
    store: GraphStore = request.app.state.store
    agent: AUPAgent = request.app.state.agent

    raw = body.model_dump()
    # Sender includes the signature in the JSON body as `_signature` (transport.py).
    # Some clients may put it in the X-AUP-Signature header instead.
    sig_hex = request.headers.get("X-AUP-Signature")
    if sig_hex and "_signature" not in raw:
        raw["_signature"] = sig_hex

    verified = await transport.verify_incoming(dict(raw), body.from_principal_id)
    if not verified:
        raise HTTPException(status_code=401, detail="Invalid message signature")

    log.info(
        "network.message_received",
        from_=body.from_principal_id,
        message_type=body.message_type,
        exchange_id=body.exchange_id,
    )

    # Persist the inbound event to the audit log so both sides have a record.
    async with store.session() as session:
        await store._audit(
            session,
            event_type=f"network.{body.message_type}.received",
            actor=body.from_principal_id,
            payload={
                "exchange_id": body.exchange_id,
                "message_type": body.message_type,
                "payload": body.payload,
            },
        )

    # Route to the dialog engine. We respond synchronously for BUNDLE_OFFER
    # by sending back a VALIDATION_RESULT; other message types are logged.
    response_msg = None
    if body.message_type == "bundle-offer":
        # Auto-validate (real impl would check grant, signatures, content_hash).
        response_msg = agent._dialog_engine.receive_offer(
            exchange_id=body.exchange_id,
            validation_passed=True,
            validation_notes="auto-validated by demo node",
        )
        # Set the from/to so the message is correctly routed back.
        response_msg.from_principal_id = PRINCIPAL_ID
        response_msg.to_principal_id = body.from_principal_id

    if response_msg is not None:
        try:
            await transport.send(response_msg)
        except Exception as e:
            log.error("network.response_send_failed", error=str(e))

    return {"status": "received", "exchange_id": body.exchange_id}


# ── LLM-driven claim inference ─────────────────────────────────────────────

@app.post("/principal/agent/infer")
async def agent_infer(
    body: InferClaimRequest,
    agent: AUPAgent = Depends(get_agent),
    store: GraphStore = Depends(get_store),
):
    """
    Ask the runtime LLM to produce ONE structured claim derived from
    `context` and (optionally) a set of input claim IDs to ground the
    inference. Provider/model is governed by LITELLM_MODEL env var.
    """
    try:
        async with store.session() as session:
            claim = await agent.produce_claim_from_inference(
                session,
                context=body.context,
                input_claim_ids=body.input_claim_ids,
            )
        return {
            "claim_id": claim.id,
            "gloss": claim.gloss,
            "modality": claim.modality,
            "epistemic_method": claim.epistemic_method,
            "confidence_point": claim.confidence_point,
            "stability": claim.stability,
        }
    except ClaimValidationError:
        raise
    except Exception as e:
        log.error("agent.infer_failed", error=str(e))
        raise HTTPException(status_code=502, detail=f"LLM inference failed: {e}")


# ── Exchange initiation ────────────────────────────────────────────────────

@app.post("/principal/exchanges")
async def initiate_exchange(
    body: InitiateExchangeRequest,
    agent: AUPAgent = Depends(get_agent),
    store: GraphStore = Depends(get_store),
):
    async with store.session() as session:
        exchange_id = await agent.initiate_exchange(
            session,
            counterparty_id=body.counterparty_id,
            bundle_id=body.bundle_id,
            grant_id=body.grant_id,
            concept_stubs=body.concept_stubs,
        )
    return {"exchange_id": exchange_id, "status": "initiated"}
