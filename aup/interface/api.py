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
from typing import Optional

import structlog
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from ..engine.claim import (
    ClaimProducer,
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


class InitiateExchangeRequest(BaseModel):
    counterparty_id: str
    bundle_id: str
    grant_id: str
    concept_stubs: list[dict] = Field(default_factory=list)


class IncomingMessageRequest(BaseModel):
    message_type: str
    from_principal_id: str
    to_principal_id: str
    exchange_id: str
    payload: dict = Field(default_factory=dict)


# ── Health / identity ──────────────────────────────────────────────────────

@app.get("/health")
async def health():
    return {"status": "ok", "principal_id": PRINCIPAL_ID}


@app.get("/.well-known/did.json")
async def did_document(request: Request):
    """Serve this node's DID Document for did:web resolution."""
    signer = request.app.state.signer
    aup_endpoint = f"http://{request.headers.get('host', 'localhost:8000')}"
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
    raw = body.model_dump()
    sig_hex = request.headers.get("X-AUP-Signature")
    if sig_hex:
        raw["_signature"] = sig_hex

    verified = await transport.verify_incoming(raw, body.from_principal_id)
    if not verified:
        raise HTTPException(status_code=401, detail="Invalid message signature")

    log.info(
        "network.message_received",
        from_=body.from_principal_id,
        message_type=body.message_type,
        exchange_id=body.exchange_id,
    )
    # TODO: route to dialog engine based on message_type
    return {"status": "received", "exchange_id": body.exchange_id}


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
