"""
Protocol engine — Dialogic phase management (spec §8).

The six phases of inter-agent exchange:
  1. Probe      — align on concepts / terminology before sharing substance
  2. Offer      — principal shares a bundle with associated grant
  3. Validate   — receiver checks structural validity and grant terms
  4. Integrate  — receiver decides what to accept, reject, or hold-attributed
  5. Respond    — receiver sends back their state / disagreements
  6. Settle     — both sides acknowledge the exchange is complete

The engine detects cyclic defeat patterns and emits request-re-probe
messages as required by spec §8.6.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Optional

import structlog

log = structlog.get_logger(__name__)


class DialogPhase(str, Enum):
    PROBE = "probe"
    OFFER = "offer"
    VALIDATE = "validate"
    INTEGRATE = "integrate"
    RESPOND = "respond"
    SETTLE = "settle"


class DialogMessageType(str, Enum):
    PROBE_REQUEST = "probe-request"
    PROBE_RESPONSE = "probe-response"
    BUNDLE_OFFER = "bundle-offer"
    VALIDATION_RESULT = "validation-result"
    INTEGRATION_RESULT = "integration-result"
    RESPONSE_BUNDLE = "response-bundle"
    SETTLEMENT_ACK = "settlement-ack"
    RE_PROBE_REQUEST = "re-probe-request"   # cyclic defeat detected
    NEGOTIATION_REJECT = "negotiation-reject"


@dataclass
class DialogMessage:
    message_type: DialogMessageType
    from_principal_id: str
    to_principal_id: str
    exchange_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    payload: dict = field(default_factory=dict)
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    signature: Optional[bytes] = None

    def to_json(self) -> str:
        return json.dumps({
            "message_type": self.message_type.value,
            "from_principal_id": self.from_principal_id,
            "to_principal_id": self.to_principal_id,
            "exchange_id": self.exchange_id,
            "payload": self.payload,
            "created_at": self.created_at.isoformat(),
        })


@dataclass
class ExchangeState:
    """Tracks the in-flight state of one bilateral exchange."""
    exchange_id: str
    initiator_principal_id: str
    counterparty_principal_id: str
    current_phase: DialogPhase = DialogPhase.PROBE
    phase_history: list[DialogPhase] = field(default_factory=list)
    offered_bundle_id: Optional[str] = None
    grant_id: Optional[str] = None
    integration_decisions: dict = field(default_factory=dict)
    defeat_cycles_detected: int = 0


class DialogEngine:
    """
    Manages the lifecycle of inter-agent exchanges.

    In production this state would be persisted to the graph store;
    for the scaffold it is in-memory (swap in a Redis / DB backend).
    """

    def __init__(self) -> None:
        self._exchanges: dict[str, ExchangeState] = {}

    # ── Initiator side ─────────────────────────────────────────────────────

    def initiate_probe(
        self,
        from_principal_id: str,
        to_principal_id: str,
        concept_stubs: list[dict],
    ) -> DialogMessage:
        exchange_id = str(uuid.uuid4())
        state = ExchangeState(
            exchange_id=exchange_id,
            initiator_principal_id=from_principal_id,
            counterparty_principal_id=to_principal_id,
        )
        self._exchanges[exchange_id] = state

        log.info("dialog.probe_initiated", exchange_id=exchange_id, to=to_principal_id)
        return DialogMessage(
            message_type=DialogMessageType.PROBE_REQUEST,
            from_principal_id=from_principal_id,
            to_principal_id=to_principal_id,
            exchange_id=exchange_id,
            payload={"concept_stubs": concept_stubs},
        )

    def send_offer(
        self,
        exchange_id: str,
        bundle_id: str,
        grant_id: str,
    ) -> DialogMessage:
        state = self._get_state(exchange_id)
        self._assert_phase(state, DialogPhase.PROBE)
        state.current_phase = DialogPhase.OFFER
        state.offered_bundle_id = bundle_id
        state.grant_id = grant_id

        return DialogMessage(
            message_type=DialogMessageType.BUNDLE_OFFER,
            from_principal_id=state.initiator_principal_id,
            to_principal_id=state.counterparty_principal_id,
            exchange_id=exchange_id,
            payload={"bundle_id": bundle_id, "grant_id": grant_id},
        )

    # ── Receiver side ──────────────────────────────────────────────────────

    def receive_offer(
        self,
        exchange_id: str,
        validation_passed: bool,
        validation_notes: Optional[str] = None,
    ) -> DialogMessage:
        state = self._get_or_create_receiver_state(exchange_id)
        state.current_phase = DialogPhase.VALIDATE

        return DialogMessage(
            message_type=DialogMessageType.VALIDATION_RESULT,
            from_principal_id=state.counterparty_principal_id,
            to_principal_id=state.initiator_principal_id,
            exchange_id=exchange_id,
            payload={
                "validation_passed": validation_passed,
                "notes": validation_notes,
            },
        )

    def record_integration_decisions(
        self,
        exchange_id: str,
        decisions: dict[str, str],  # claim_id → "accept" | "reject" | "hold-attributed"
    ) -> DialogMessage:
        """
        Receiver records per-claim integration decisions.
        Partial integration is the normal case (spec §1).
        """
        state = self._get_state(exchange_id)
        state.current_phase = DialogPhase.INTEGRATE
        state.integration_decisions = decisions

        # Detect defeat cycles — if the same claim is flip-flopping, request re-probe
        if self._has_defeat_cycle(decisions):
            state.defeat_cycles_detected += 1
            log.warning(
                "dialog.defeat_cycle_detected",
                exchange_id=exchange_id,
                count=state.defeat_cycles_detected,
            )
            return DialogMessage(
                message_type=DialogMessageType.RE_PROBE_REQUEST,
                from_principal_id=state.counterparty_principal_id,
                to_principal_id=state.initiator_principal_id,
                exchange_id=exchange_id,
                payload={"reason": "cyclic defeat pattern detected, re-probing required"},
            )

        return DialogMessage(
            message_type=DialogMessageType.INTEGRATION_RESULT,
            from_principal_id=state.counterparty_principal_id,
            to_principal_id=state.initiator_principal_id,
            exchange_id=exchange_id,
            payload={"decisions": decisions},
        )

    def settle(self, exchange_id: str, from_principal_id: str) -> DialogMessage:
        state = self._get_state(exchange_id)
        state.current_phase = DialogPhase.SETTLE
        to = (
            state.counterparty_principal_id
            if from_principal_id == state.initiator_principal_id
            else state.initiator_principal_id
        )
        log.info("dialog.settled", exchange_id=exchange_id)
        return DialogMessage(
            message_type=DialogMessageType.SETTLEMENT_ACK,
            from_principal_id=from_principal_id,
            to_principal_id=to,
            exchange_id=exchange_id,
            payload={},
        )

    # ── Helpers ────────────────────────────────────────────────────────────

    def _get_state(self, exchange_id: str) -> ExchangeState:
        if exchange_id not in self._exchanges:
            raise KeyError(f"No exchange found for id {exchange_id}")
        return self._exchanges[exchange_id]

    def _get_or_create_receiver_state(self, exchange_id: str) -> ExchangeState:
        if exchange_id not in self._exchanges:
            # Receiver side: create state from incoming message
            self._exchanges[exchange_id] = ExchangeState(
                exchange_id=exchange_id,
                initiator_principal_id="",
                counterparty_principal_id="",
            )
        return self._exchanges[exchange_id]

    def _assert_phase(self, state: ExchangeState, expected: DialogPhase) -> None:
        if state.current_phase != expected:
            raise ValueError(
                f"Invalid phase transition: expected {expected}, got {state.current_phase}"
            )

    def _has_defeat_cycle(self, decisions: dict[str, str]) -> bool:
        """
        Simplified cycle detector: flags if any claim appears in both
        accepted and rejected groups across multiple rounds.
        Real implementation would track decision history per-claim.
        """
        return False  # placeholder — extend with history tracking
