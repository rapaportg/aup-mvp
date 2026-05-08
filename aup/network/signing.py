"""
Cryptographic signing and verification using Ed25519 (via PyNaCl / libsodium).

Every protocol message and claim is signed by the issuing principal's key.
Recipients verify signatures using the public key from DID Document resolution.

Key management:
- Self-hosted: key is a PEM file on the principal's own filesystem
- Managed: key is held custodially; the provider MUST NOT use it without
  principal authorization (threshold schemes / HSMs are the production answer)

This module implements the self-hosted path. Managed key management is
a separate integration point (KMS, HSM, etc.).
"""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
from typing import Optional

import nacl.encoding
import nacl.exceptions
import nacl.signing
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)


class Signer:
    """Signs arbitrary byte payloads with the principal's Ed25519 private key."""

    def __init__(self, private_key: Ed25519PrivateKey) -> None:
        self._key = private_key
        raw = private_key.private_bytes(
            serialization.Encoding.Raw,
            serialization.PrivateFormat.Raw,
            serialization.NoEncryption(),
        )
        self._signing_key = nacl.signing.SigningKey(raw)

    @classmethod
    def from_pem_file(cls, path: str | Path) -> "Signer":
        pem = Path(path).read_bytes()
        key = serialization.load_pem_private_key(pem, password=None)
        assert isinstance(key, Ed25519PrivateKey)
        return cls(key)

    @classmethod
    def generate(cls) -> "Signer":
        """Generate a new Ed25519 key pair (for dev / testing)."""
        key = Ed25519PrivateKey.generate()
        return cls(key)

    def sign(self, payload: bytes) -> bytes:
        """Returns a 64-byte detached Ed25519 signature."""
        signed = self._signing_key.sign(payload)
        return signed.signature  # detached

    def sign_json(self, obj: dict) -> bytes:
        """Canonical JSON → bytes → sign."""
        payload = json.dumps(obj, sort_keys=True).encode("utf-8")
        return self.sign(payload)

    @property
    def public_key_bytes(self) -> bytes:
        return bytes(self._signing_key.verify_key)

    @property
    def public_key_b64(self) -> str:
        return base64.b64encode(self.public_key_bytes).decode()

    def save_pem(self, path: str | Path) -> None:
        pem = self._key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
        Path(path).write_bytes(pem)


class Verifier:
    """Verifies Ed25519 signatures using a principal's public key."""

    def __init__(self, public_key_bytes: bytes) -> None:
        self._verify_key = nacl.signing.VerifyKey(public_key_bytes)

    @classmethod
    def from_b64(cls, b64: str) -> "Verifier":
        return cls(base64.b64decode(b64))

    def verify(self, payload: bytes, signature: bytes) -> bool:
        try:
            self._verify_key.verify(payload, signature)
            return True
        except nacl.exceptions.BadSignatureError:
            return False

    def verify_json(self, obj: dict, signature: bytes) -> bool:
        payload = json.dumps(obj, sort_keys=True).encode("utf-8")
        return self.verify(payload, signature)


def load_or_generate_signer(key_file: Optional[str] = None) -> Signer:
    """Load signer from env-configured key file, or generate one for dev."""
    path = key_file or os.environ.get("AUP_SIGNING_KEY_FILE")
    if path and Path(path).exists():
        return Signer.from_pem_file(path)
    signer = Signer.generate()
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        signer.save_pem(path)
    return signer
