"""
Network layer — HTTP/mTLS transport for inter-agent message exchange.

All messages are JSON-serialized DialogMessage objects, signed by the
sender and verified by the receiver using DID:web-resolved public keys.

Transport is decoupled from the protocol engine: the engine produces
DialogMessage objects; this layer serializes, signs, and delivers them.
"""

from __future__ import annotations

import json
from typing import Optional

import httpx
import structlog

from ..engine.dialog import DialogMessage
from .did_web import DIDWebResolver
from .signing import Signer, Verifier

log = structlog.get_logger(__name__)


class AUPTransport:
    """
    Sends and receives signed DialogMessage objects over HTTPS.

    In production, replace httpx with a queue-backed sender
    (e.g., NATS, Redis Streams) for reliability under network partitions.
    """

    def __init__(
        self,
        signer: Signer,
        resolver: DIDWebResolver,
        http_client: Optional[httpx.AsyncClient] = None,
    ) -> None:
        self._signer = signer
        self._resolver = resolver
        self._client = http_client or httpx.AsyncClient(timeout=30.0, trust_env=False)

    async def send(self, message: DialogMessage) -> bool:
        """
        Resolve the recipient's AUP endpoint, sign the message,
        and deliver via HTTP POST.
        """
        doc = await self._resolver.resolve(message.to_principal_id)
        if doc is None:
            log.error("transport.recipient_not_resolved", to=message.to_principal_id)
            return False

        endpoint = self._resolver.get_aup_endpoint(doc)
        if endpoint is None:
            log.error("transport.no_aup_endpoint", to=message.to_principal_id)
            return False

        payload_dict = json.loads(message.to_json())
        signature = self._signer.sign_json(payload_dict)
        payload_dict["_signature"] = signature.hex()

        log.info(
            "transport.sending",
            to=message.to_principal_id,
            message_type=message.message_type,
            exchange_id=message.exchange_id,
        )

        try:
            resp = await self._client.post(
                f"{endpoint}/messages",
                json=payload_dict,
                headers={
                    "Content-Type": "application/json",
                    "X-AUP-From": message.from_principal_id,
                    "X-AUP-Exchange": message.exchange_id,
                },
            )
            resp.raise_for_status()
            return True
        except httpx.HTTPError as exc:
            log.error("transport.send_failed", error=str(exc), to=message.to_principal_id)
            return False

    async def verify_incoming(
        self,
        raw_payload: dict,
        from_principal_id: str,
    ) -> bool:
        """
        Verify the signature on an incoming message.
        Fetches the sender's public key via DID:web resolution.
        """
        sig_hex = raw_payload.pop("_signature", None)
        if not sig_hex:
            log.warning("transport.missing_signature", from_=from_principal_id)
            return False

        doc = await self._resolver.resolve(from_principal_id)
        if doc is None:
            log.warning("transport.sender_not_resolved", from_=from_principal_id)
            return False

        pub_key_bytes = self._resolver.get_public_key_bytes(doc)
        if pub_key_bytes is None:
            return False

        verifier = Verifier(pub_key_bytes)
        signature = bytes.fromhex(sig_hex)
        return verifier.verify_json(raw_payload, signature)
