"""
Agent Runtime — LiteLLM + LangGraph wrapper.

This is the AI process that produces and consumes claims on the
principal's behalf. It sits above the protocol engine and below the
principal interface.

Key design constraints (from spec §2.4):
  - Honest provenance: outputs go through ClaimProducer which validates
    that declared method matches actual derivation.
  - Structured-from-the-start: the agent produces Claim objects natively,
    not free text that gets wrapped later.
  - Modality discrimination: the LLM is explicitly prompted to classify
    each output as assertive / hypothetical / assumption / referential.

LangGraph is used for the stateful exchange graph (probe → offer →
validate → integrate → respond → settle). Each node in the graph
corresponds to a DialogPhase.
"""

from __future__ import annotations

import os
from typing import Any, Optional

import structlog
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, StateGraph
from litellm import acompletion

from ..engine.claim import (
    ClaimProducer,
    EpistemicMethod,
    Modality,
    ProvenanceSpec,
    Stability,
)
from ..engine.dialog import DialogEngine, DialogPhase
from ..engine.grant import GrantEvaluator
from ..network.transport import AUPTransport
from ..storage import GraphStore

log = structlog.get_logger(__name__)

# ── System prompt for structured claim production ──────────────────────────

CLAIM_PRODUCTION_PROMPT = """\
You are an AUP agent acting as a custodian for your principal.
When producing claims, you MUST classify each output with:
  - modality: assertive | hypothetical | assumption | referential
  - epistemic_method: observed | retrieved-from-tool | inferred-deductive |
    inferred-abductive | inferred-analogical | stipulated
  - confidence_point: float in [0, 1]
  - stability: robust | fragile | speculative
  - source_description: where this belief came from

Do NOT produce claims whose epistemic_method you cannot justify.
Do NOT assert things as 'assertive' that are actually hypotheses.
Structural honesty is enforced by the protocol engine — mismatches will
be rejected.

Respond in JSON with keys: gloss, modality, epistemic_method,
confidence_point, stability, source_description, input_claim_ids (list).
"""


# ── Agent state for LangGraph ──────────────────────────────────────────────

class AgentState(dict):
    """Typed dict for LangGraph state nodes."""
    principal_id: str
    exchange_id: Optional[str]
    current_phase: DialogPhase
    messages: list[dict]
    pending_claims: list[dict]
    error: Optional[str]


# ── AUP Agent ─────────────────────────────────────────────────────────────

class AUPAgent:
    """
    Orchestrates the full claim production and exchange lifecycle.

    Usage::

        agent = AUPAgent(
            principal_id="did:web:example.org:alice",
            store=store,
            transport=transport,
        )

        # Produce a claim from a tool result
        claim = await agent.produce_claim_from_tool(
            session=session,
            tool_name="rvtools_export",
            tool_result={"avg_cpu": 0.18, "cluster": "NCAR-ML"},
            gloss="NCAR-ML avg CPU utilization is 18% over 90 days",
        )

        # Initiate an exchange with a counterparty
        await agent.initiate_exchange(
            session=session,
            counterparty_id="did:web:example.org:bob",
            bundle_id=bundle.id,
            grant_id=grant.id,
        )
    """

    def __init__(
        self,
        principal_id: str,
        store: GraphStore,
        transport: AUPTransport,
        model: Optional[str] = None,
    ) -> None:
        self._principal_id = principal_id
        self._store = store
        self._transport = transport
        self._model = model or os.environ.get("LITELLM_MODEL", "openai/gpt-4o-mini")
        self._claim_producer = ClaimProducer(store)
        self._grant_evaluator = GrantEvaluator()
        self._dialog_engine = DialogEngine()

        # Build LangGraph for exchange orchestration
        self._exchange_graph = self._build_exchange_graph()

    # ── Claim production ───────────────────────────────────────────────────

    async def produce_claim_from_tool(
        self,
        session: Any,
        *,
        tool_name: str,
        tool_call_id: str,
        tool_result: dict,
        gloss: str,
        confidence_point: float = 0.9,
        stability: Stability = Stability.ROBUST,
    ):
        """
        Produce a claim from a tool call result.
        Epistemic method is automatically set to RETRIEVED_FROM_TOOL.
        """
        return await self._claim_producer.produce(
            session,
            principal_id=self._principal_id,
            gloss=gloss,
            modality=Modality.ASSERTIVE,
            confidence_point=confidence_point,
            stability=stability,
            provenance=ProvenanceSpec(
                method=EpistemicMethod.RETRIEVED_FROM_TOOL,
                tool_call_id=tool_call_id,
                source_description=f"Tool: {tool_name}",
            ),
        )

    async def produce_claim_from_inference(
        self,
        session: Any,
        *,
        context: str,
        input_claim_ids: list[str],
        method: EpistemicMethod = EpistemicMethod.INFERRED_ABDUCTIVE,
    ):
        """
        Ask the LLM to produce a structured claim via inference.
        The LLM is prompted to explicitly classify modality, method,
        confidence, and stability.
        """
        messages = [
            {"role": "system", "content": CLAIM_PRODUCTION_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Given the following context, produce ONE inference claim:\n\n{context}"
                ),
            },
        ]

        response = await acompletion(
            model=self._model,
            messages=messages,
            response_format={"type": "json_object"},
        )

        import json
        raw = json.loads(response.choices[0].message.content)
        log.info("agent.llm_claim_produced", gloss=raw.get("gloss", "")[:80])

        return await self._claim_producer.produce(
            session,
            principal_id=self._principal_id,
            gloss=raw["gloss"],
            modality=Modality(raw.get("modality", "assertive")),
            confidence_point=float(raw.get("confidence_point", 0.7)),
            stability=Stability(raw.get("stability", "fragile")),
            provenance=ProvenanceSpec(
                method=EpistemicMethod(raw.get("epistemic_method", method.value)),
                source_description=raw.get("source_description"),
                input_claim_ids=input_claim_ids,
            ),
        )

    # ── Exchange orchestration ─────────────────────────────────────────────

    async def initiate_exchange(
        self,
        session: Any,
        *,
        counterparty_id: str,
        bundle_id: str,
        grant_id: str,
        concept_stubs: Optional[list[dict]] = None,
    ) -> str:
        """Initiate a full dialogic exchange. Returns exchange_id."""
        probe_msg = self._dialog_engine.initiate_probe(
            from_principal_id=self._principal_id,
            to_principal_id=counterparty_id,
            concept_stubs=concept_stubs or [],
        )

        await self._transport.send(probe_msg)

        # After probe response (simplified: assume immediate offer)
        offer_msg = self._dialog_engine.send_offer(
            exchange_id=probe_msg.exchange_id,
            bundle_id=bundle_id,
            grant_id=grant_id,
        )
        await self._transport.send(offer_msg)
        return probe_msg.exchange_id

    # ── LangGraph exchange graph ───────────────────────────────────────────

    def _build_exchange_graph(self):
        """
        Build a LangGraph StateGraph for the 6-phase exchange lifecycle.
        Each node handles one phase and transitions to the next.
        """
        graph = StateGraph(AgentState)

        graph.add_node("probe", self._node_probe)
        graph.add_node("offer", self._node_offer)
        graph.add_node("validate", self._node_validate)
        graph.add_node("integrate", self._node_integrate)
        graph.add_node("respond", self._node_respond)
        graph.add_node("settle", self._node_settle)

        graph.set_entry_point("probe")
        graph.add_edge("probe", "offer")
        graph.add_edge("offer", "validate")
        graph.add_edge("validate", "integrate")
        graph.add_edge("integrate", "respond")
        graph.add_edge("respond", "settle")
        graph.add_edge("settle", END)

        return graph.compile()

    async def _node_probe(self, state: AgentState) -> AgentState:
        log.info("langgraph.probe", principal=self._principal_id)
        state["current_phase"] = DialogPhase.PROBE
        return state

    async def _node_offer(self, state: AgentState) -> AgentState:
        state["current_phase"] = DialogPhase.OFFER
        return state

    async def _node_validate(self, state: AgentState) -> AgentState:
        state["current_phase"] = DialogPhase.VALIDATE
        return state

    async def _node_integrate(self, state: AgentState) -> AgentState:
        state["current_phase"] = DialogPhase.INTEGRATE
        return state

    async def _node_respond(self, state: AgentState) -> AgentState:
        state["current_phase"] = DialogPhase.RESPOND
        return state

    async def _node_settle(self, state: AgentState) -> AgentState:
        state["current_phase"] = DialogPhase.SETTLE
        log.info("langgraph.exchange_settled", exchange_id=state.get("exchange_id"))
        return state
