"""
DID:web resolver and DID Document generator.

DID:web maps decentralized identifiers to HTTPS endpoints using existing
DNS and TLS infrastructure. This is the recommended discovery mechanism
for early AUP deployment (spec §4.1).

Resolution:
  did:web:example.org        →  https://example.org/.well-known/did.json
  did:web:example.org:alice  →  https://example.org/alice/did.json

The node serves its own DID Document at GET /.well-known/did.json.
The transport layer fetches counterparty DID Documents during discovery.
"""

from __future__ import annotations

import base64
import json
from dataclasses import dataclass, field
from typing import Optional
from urllib.parse import quote, unquote

import httpx
import structlog

log = structlog.get_logger(__name__)


# ── DID Document types ────────────────────────────────────────────────────

@dataclass
class VerificationMethod:
    id: str                      # e.g. "did:web:example.org#key-1"
    type: str = "Ed25519VerificationKey2020"
    controller: str = ""
    public_key_multibase: str = ""


@dataclass
class ServiceEndpoint:
    id: str
    type: str                    # "AUPEndpoint" | "LinkedDomains" | …
    service_endpoint: str        # URL


@dataclass
class DIDDocument:
    id: str                      # the DID itself
    verification_method: list[VerificationMethod] = field(default_factory=list)
    authentication: list[str] = field(default_factory=list)
    assertion_method: list[str] = field(default_factory=list)
    service: list[ServiceEndpoint] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "@context": [
                "https://www.w3.org/ns/did/v1",
                "https://w3id.org/security/suites/ed25519-2020/v1",
            ],
            "id": self.id,
            "verificationMethod": [
                {
                    "id": vm.id,
                    "type": vm.type,
                    "controller": vm.controller or self.id,
                    "publicKeyMultibase": vm.public_key_multibase,
                }
                for vm in self.verification_method
            ],
            "authentication": self.authentication,
            "assertionMethod": self.assertion_method,
            "service": [
                {
                    "id": svc.id,
                    "type": svc.type,
                    "serviceEndpoint": svc.service_endpoint,
                }
                for svc in self.service
            ],
        }


# ── DID Document builder ───────────────────────────────────────────────────

def build_did_document(
    principal_id: str,
    public_key_bytes: bytes,
    aup_endpoint: str,
) -> DIDDocument:
    """
    Build the DID Document this node will serve at /.well-known/did.json.
    The public_key_multibase uses the 'z' prefix (base58btc) as per
    Ed25519VerificationKey2020.
    """
    import base58  # pip install base58  (add to pyproject.toml)
    key_multibase = "z" + base58.b58encode(public_key_bytes).decode()

    key_id = f"{principal_id}#key-1"
    return DIDDocument(
        id=principal_id,
        verification_method=[
            VerificationMethod(
                id=key_id,
                controller=principal_id,
                public_key_multibase=key_multibase,
            )
        ],
        authentication=[key_id],
        assertion_method=[key_id],
        service=[
            ServiceEndpoint(
                id=f"{principal_id}#aup",
                type="AUPEndpoint",
                service_endpoint=aup_endpoint,
            )
        ],
    )


# ── Resolver ──────────────────────────────────────────────────────────────

class DIDWebResolver:
    """
    Resolves did:web identifiers to DID Documents.

    Caches resolved documents in memory; production implementations should
    add a short TTL cache (Redis or similar) with background refresh.
    """

    def __init__(self, http_client: Optional[httpx.AsyncClient] = None) -> None:
        self._client = http_client or httpx.AsyncClient(timeout=10.0, trust_env=False)
        self._cache: dict[str, DIDDocument] = {}

    @staticmethod
    def did_to_url(did: str) -> str:
        """
        Convert a did:web DID to its resolution URL.
        did:web:example.org        → https://example.org/.well-known/did.json
        did:web:example.org:alice  → https://example.org/alice/did.json
        """
        if not did.startswith("did:web:"):
            raise ValueError(f"Not a did:web DID: {did}")
        suffix = did[len("did:web:"):]
        parts = suffix.split(":")
        domain = unquote(parts[0])
        path_parts = [unquote(p) for p in parts[1:]]

        if path_parts:
            path = "/" + "/".join(path_parts) + "/did.json"
        else:
            path = "/.well-known/did.json"

        # Local-development escape hatch: allow HTTP for localhost / 127.0.0.1
        # so two-node demos work without TLS. Production did:web is HTTPS-only.
        host_only = domain.split(":", 1)[0]
        scheme = "http" if host_only in ("localhost", "127.0.0.1") else "https"
        return f"{scheme}://{domain}{path}"

    async def resolve(self, did: str) -> Optional[DIDDocument]:
        if did in self._cache:
            return self._cache[did]

        url = self.did_to_url(did)
        log.info("did_web.resolving", did=did, url=url)

        try:
            resp = await self._client.get(url)
            resp.raise_for_status()
            data = resp.json()
        except Exception as exc:
            log.warning("did_web.resolution_failed", did=did, error=str(exc))
            return None

        doc = self._parse_document(data)
        self._cache[did] = doc
        return doc

    def _parse_document(self, data: dict) -> DIDDocument:
        vms = [
            VerificationMethod(
                id=vm["id"],
                type=vm.get("type", "Ed25519VerificationKey2020"),
                controller=vm.get("controller", ""),
                public_key_multibase=vm.get("publicKeyMultibase", ""),
            )
            for vm in data.get("verificationMethod", [])
        ]
        services = [
            ServiceEndpoint(
                id=svc["id"],
                type=svc.get("type", ""),
                service_endpoint=svc.get("serviceEndpoint", ""),
            )
            for svc in data.get("service", [])
        ]
        return DIDDocument(
            id=data["id"],
            verification_method=vms,
            authentication=data.get("authentication", []),
            assertion_method=data.get("assertionMethod", []),
            service=services,
        )

    def get_aup_endpoint(self, doc: DIDDocument) -> Optional[str]:
        for svc in doc.service:
            if svc.type == "AUPEndpoint":
                return svc.service_endpoint
        return None

    def get_public_key_bytes(self, doc: DIDDocument, key_id: Optional[str] = None) -> Optional[bytes]:
        """Extract raw Ed25519 public key bytes from a DID Document."""
        import base58
        for vm in doc.verification_method:
            if key_id and vm.id != key_id:
                continue
            if vm.public_key_multibase.startswith("z"):
                return base58.b58decode(vm.public_key_multibase[1:])
        return None
