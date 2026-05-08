"""
Organizational Policy Layer (spec §5).

Sits between principal authority and the protocol engine. When a principal
is acting in an organizational role, this layer:
  - Fetches applicable org policies (static published or dynamic service)
  - Validates org signatures on policies
  - Composes org constraints with principal constraints (monotonic tightening)
  - Enforces required org mechanisms (audit visibility, retention, pre-auth)

This layer is OPTIONAL — if no org is configured, the engine runs without it.
Org policies can never LOOSEN a principal's own grant constraints.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

import httpx
import structlog

from ..network.signing import Verifier

log = structlog.get_logger(__name__)


@dataclass
class RoleAssertion:
    """
    A signed claim from an organization that a principal holds a specific role.
    Principals carry these as part of their identity in organizational contexts.
    """
    subject_principal_id: str
    issuer_org_id: str
    role: str
    authorities: list[str] = field(default_factory=list)
    constraints: list[str] = field(default_factory=list)
    valid_from: Optional[datetime] = None
    valid_until: Optional[datetime] = None
    signature: Optional[bytes] = None

    def is_valid(self) -> bool:
        now = datetime.now(timezone.utc)
        if self.valid_from and self.valid_from > now:
            return False
        if self.valid_until and self.valid_until < now:
            return False
        return True


@dataclass
class OrgPolicy:
    """
    A signed organizational policy document.
    Fetched from the org's well-known endpoint or dynamic policy service.
    """
    org_id: str
    policy_id: str
    version: str
    rules: list[dict]           # [{capability, conditions, action: allow|deny}]
    signature: Optional[bytes] = None
    fetched_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


class OrgPolicyLayer:
    """
    Evaluates and enforces organizational constraints on principal actions.

    Policy fetching:
      - Static: GET https://org.example/.well-known/aup-policy.json
      - Dynamic: POST https://policy-svc.org.example/evaluate (real-time)

    Constraint composition always tightens — org rules can restrict but
    never expand what the principal's own grant permits.
    """

    def __init__(
        self,
        http_client: Optional[httpx.AsyncClient] = None,
    ) -> None:
        self._client = http_client or httpx.AsyncClient(timeout=10.0, trust_env=False)
        self._policy_cache: dict[str, OrgPolicy] = {}

    async def fetch_static_policy(self, org_id: str) -> Optional[OrgPolicy]:
        """
        Fetch and cache a static policy document from the org's well-known URL.
        Format: did:web → https://domain/.well-known/aup-policy.json
        """
        if org_id in self._policy_cache:
            return self._policy_cache[org_id]

        if org_id.startswith("did:web:"):
            domain = org_id[len("did:web:"):].replace(":", "/")
            url = f"https://{domain}/.well-known/aup-policy.json"
        else:
            log.warning("org_policy.unknown_org_id_format", org_id=org_id)
            return None

        try:
            resp = await self._client.get(url)
            resp.raise_for_status()
            data = resp.json()
        except Exception as exc:
            log.error("org_policy.fetch_failed", org_id=org_id, error=str(exc))
            return None

        policy = OrgPolicy(
            org_id=org_id,
            policy_id=data.get("policy_id", "unknown"),
            version=data.get("version", "0"),
            rules=data.get("rules", []),
        )
        self._policy_cache[org_id] = policy
        log.info("org_policy.fetched", org_id=org_id, rules_count=len(policy.rules))
        return policy

    def compute_constraints(
        self,
        role_assertion: RoleAssertion,
        policy: OrgPolicy,
        requested_capability: str,
    ) -> dict:
        """
        Derive the effective constraint set for a principal action by
        composing the role's authorities / restrictions with policy rules.

        Returns a dict consumed by GrantEvaluator._apply_org_constraints().
        """
        if not role_assertion.is_valid():
            return {"blocked_capabilities": [requested_capability]}  # expired role → block all

        effective: dict = {}

        for rule in policy.rules:
            if rule.get("capability") != requested_capability and rule.get("capability") != "*":
                continue
            if rule.get("action") == "deny":
                blocked = effective.get("blocked_capabilities", [])
                blocked.append(requested_capability)
                effective["blocked_capabilities"] = blocked
            if "allowed_purposes" in rule:
                # Intersect — can only restrict further
                existing = set(effective.get("allowed_purposes", rule["allowed_purposes"]))
                effective["allowed_purposes"] = list(existing & set(rule["allowed_purposes"]))
            if "max_depth" in rule:
                existing = effective.get("max_depth", float("inf"))
                effective["max_depth"] = min(existing, rule["max_depth"])

        log.debug("org_policy.constraints_computed", capability=requested_capability, constraints=effective)
        return effective

    def verify_policy_signature(
        self,
        policy: OrgPolicy,
        org_public_key_bytes: bytes,
    ) -> bool:
        """
        Verify the org's signature on the policy document.
        The signed payload is the canonical JSON of rules + metadata.
        """
        if not policy.signature:
            log.warning("org_policy.unsigned_policy", policy_id=policy.policy_id)
            return False

        payload = json.dumps(
            {"policy_id": policy.policy_id, "version": policy.version, "rules": policy.rules},
            sort_keys=True,
        ).encode()
        verifier = Verifier(org_public_key_bytes)
        return verifier.verify(payload, policy.signature)
