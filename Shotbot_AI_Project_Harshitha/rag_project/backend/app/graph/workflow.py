"""
LangGraph Workflow Engine
Implements the graph-based control flow for the RAG Customer Support Assistant

Graph Nodes:
  1. intent_detection_node   → Classifies user query intent
  2. retrieval_node          → Fetches relevant chunks from ChromaDB
  3. confidence_check_node   → Evaluates retrieval confidence
  4. response_generation_node→ Generates LLM answer using context
  5. hitl_escalation_node    → Escalates to human agent if needed
  6. output_node             → Formats and finalizes response

Edges (Conditional Routing):
  - After confidence_check: route to response_generation OR hitl_escalation
  - After intent_detection: route to hitl_escalation if flagged keywords
"""

import logging
import time
from typing import TypedDict, Optional, List, Literal, Annotated
from datetime import datetime

from langgraph.graph import StateGraph, END
from openai import OpenAI

from app.core.config import settings
from app.core.vector_store import vector_store

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# STATE DEFINITION
# ─────────────────────────────────────────────
class SupportState(TypedDict):
    session_id: str
    query: str
    conversation_history: List[dict]
    intent: Optional[str]
    retrieved_chunks: List[dict]
    confidence: float
    answer: Optional[str]
    is_escalated: bool
    escalation_reason: Optional[str]
    escalation_status: str
    human_response: Optional[str]
    error: Optional[str]
    processing_start: float


# ─────────────────────────────────────────────
# NODE FUNCTIONS
# ─────────────────────────────────────────────

def intent_detection_node(state: SupportState) -> SupportState:
    """
    Node 1: Classify user intent using keyword + LLM classification.
    Triggers immediate HITL escalation for sensitive intents.
    """
    query = state["query"].lower()
    state["processing_start"] = time.time()

    # Check for HITL trigger keywords
    hitl_triggers = settings.HITL_KEYWORDS
    for keyword in hitl_triggers:
        if keyword in query:
            state["intent"] = "hitl_required"
            state["escalation_reason"] = f"Sensitive keyword detected: '{keyword}'"
            logger.info(f"HITL triggered by keyword: {keyword}")
            return state

    # Simple intent classification via keyword matching
    intent_map = {
        "order_status": ["order", "track", "tracking", "where is", "shipment status", "delivery status"],
        "return_refund": ["return", "refund", "money back", "cancel order", "exchange"],
        "shipping": ["shipping", "delivery", "deliver", "ship", "shipping cost", "free shipping"],
        "product_info": ["product", "item", "size", "color", "specification", "price", "cost", "availability"],
        "account": ["account", "login", "password", "profile", "sign in", "register"],
        "complaint": ["wrong", "damaged", "broken", "defective", "not working", "poor quality"],
    }

    detected_intent = "general"
    for intent, keywords in intent_map.items():
        if any(kw in query for kw in keywords):
            detected_intent = intent
            break

    state["intent"] = detected_intent
    logger.info(f"Intent detected: {detected_intent}")
    return state


def retrieval_node(state: SupportState) -> SupportState:
    """
    Node 2: Retrieve relevant document chunks from ChromaDB using semantic search.
    """
    try:
        query = state["query"]
        results = vector_store.retrieve(query, top_k=settings.TOP_K_RESULTS)
        state["retrieved_chunks"] = results

        if results:
            avg_score = sum(r["relevance_score"] for r in results) / len(results)
            state["confidence"] = avg_score
        else:
            state["confidence"] = 0.0

        logger.info(f"Retrieved {len(results)} chunks. Avg confidence: {state['confidence']:.3f}")
    except Exception as e:
        logger.error(f"Retrieval error: {e}")
        state["retrieved_chunks"] = []
        state["confidence"] = 0.0
        state["error"] = str(e)

    return state


def confidence_check_node(state: SupportState) -> SupportState:
    """
    Node 3: Evaluate retrieval confidence to decide routing.
    Low confidence → HITL escalation
    """
    confidence = state["confidence"]
    threshold = settings.CONFIDENCE_THRESHOLD

    if confidence < threshold and not state.get("is_escalated"):
        if len(state["retrieved_chunks"]) == 0:
            state["is_escalated"] = True
            state["escalation_reason"] = "No relevant information found in knowledge base"
            logger.info("Escalating: no relevant chunks found")
        elif confidence < 0.2:
            state["is_escalated"] = True
            state["escalation_reason"] = f"Low confidence score ({confidence:.2f}) - query requires human expertise"
            logger.info(f"Escalating: low confidence {confidence:.3f}")

    return state


def response_generation_node(state: SupportState) -> SupportState:
    """
    Node 4: Generate a contextual answer using OpenAI GPT with retrieved chunks.
    Uses a carefully engineered system prompt for e-commerce support.
    """
    try:
        client = OpenAI(api_key=settings.OPENAI_API_KEY)

        # Build context from retrieved chunks
        context_parts = []
        for i, chunk in enumerate(state["retrieved_chunks"]):
            context_parts.append(f"[Context {i+1}] (Relevance: {chunk['relevance_score']:.2f})\n{chunk['content']}")

        context = "\n\n".join(context_parts) if context_parts else "No specific context available."

        # Build conversation history
        history = state.get("conversation_history", [])
        messages = [
            {
                "role": "system",
                "content": (
                    "You are ShopBot, a professional and empathetic customer support assistant "
                    "for an e-commerce platform. You help customers with orders, shipping, returns, "
                    "refunds, product information, and account issues.\n\n"
                    "Guidelines:\n"
                    "- Be concise, warm, and solution-focused\n"
                    "- Use only the provided context to answer\n"
                    "- If unsure, say so clearly rather than guessing\n"
                    "- For policy questions, cite relevant policy details\n"
                    "- Always end with an offer to help further\n\n"
                    f"Knowledge Base Context:\n{context}"
                )
            }
        ]

        # Add conversation history (last 4 turns)
        for turn in history[-4:]:
            messages.append(turn)

        messages.append({"role": "user", "content": state["query"]})

        response = client.chat.completions.create(
            model=settings.OPENAI_MODEL,
            messages=messages,
            temperature=0.3,
            max_tokens=600
        )

        state["answer"] = response.choices[0].message.content
        state["is_escalated"] = False
        state["escalation_status"] = "none"
        logger.info("Response generated successfully")

    except Exception as e:
        logger.error(f"LLM generation error: {e}")
        state["answer"] = "I'm sorry, I encountered an error generating a response. Please try again."
        state["error"] = str(e)

    return state


def hitl_escalation_node(state: SupportState) -> SupportState:
    """
    Node 5: Human-in-the-Loop escalation handler.
    Simulates human agent response with mock escalation workflow.
    """
    state["is_escalated"] = True
    state["escalation_status"] = "pending"

    reason = state.get("escalation_reason", "Query requires human attention")

    # Simulate acknowledgment response to customer
    state["answer"] = (
        f"I understand your concern and I want to make sure you get the best help possible. "
        f"Your query has been escalated to our specialized support team. "
        f"A human agent will review your case and respond within 2-4 hours. "
        f"Your ticket has been created. Is there anything else I can note for the agent?"
    )

    # Simulate human agent response (auto-mock for demo)
    mock_human_responses = {
        "hitl_required": (
            "Hello! I'm Alex from the specialized support team. I've reviewed your case "
            "and I'll personally ensure this is resolved. Please allow 24 hours for a full "
            "investigation. We take all concerns seriously and will follow up via email."
        ),
        "low_confidence": (
            "Hi there! I'm Sarah from customer support. Your question is quite specific "
            "and I've escalated it to our product specialist team. They'll reach out with "
            "a detailed answer within 4 hours. Thank you for your patience!"
        ),
        "no_context": (
            "Hello! I'm Mike from the support team. I see your query wasn't answered "
            "by our automated system. I've looked into this and will provide you with "
            "a personalized response shortly. Please check your email in 2 hours."
        )
    }

    escalation_type = "hitl_required" if state["intent"] == "hitl_required" else (
        "low_confidence" if state["confidence"] < 0.2 else "no_context"
    )

    state["human_response"] = mock_human_responses.get(escalation_type, mock_human_responses["hitl_required"])
    state["escalation_status"] = "resolved"

    logger.info(f"HITL escalation processed. Reason: {reason}")
    return state


def output_node(state: SupportState) -> SupportState:
    """
    Node 6: Final output formatting and state cleanup.
    """
    if not state.get("answer"):
        state["answer"] = "I apologize, but I couldn't process your request. Please try again."

    logger.info(f"Output finalized. Escalated: {state['is_escalated']}")
    return state


# ─────────────────────────────────────────────
# ROUTING FUNCTIONS
# ─────────────────────────────────────────────

def route_after_intent(state: SupportState) -> Literal["retrieval", "hitl_escalation"]:
    """Route immediately to HITL if sensitive intent detected"""
    if state.get("intent") == "hitl_required":
        return "hitl_escalation"
    return "retrieval"


def route_after_confidence(state: SupportState) -> Literal["response_generation", "hitl_escalation"]:
    """Route based on retrieval confidence"""
    if state.get("is_escalated"):
        return "hitl_escalation"
    return "response_generation"


# ─────────────────────────────────────────────
# GRAPH CONSTRUCTION
# ─────────────────────────────────────────────

def build_support_graph():
    """Build and compile the LangGraph workflow"""
    workflow = StateGraph(SupportState)

    # Add nodes
    workflow.add_node("intent_detection", intent_detection_node)
    workflow.add_node("retrieval", retrieval_node)
    workflow.add_node("confidence_check", confidence_check_node)
    workflow.add_node("response_generation", response_generation_node)
    workflow.add_node("hitl_escalation", hitl_escalation_node)
    workflow.add_node("output", output_node)

    # Set entry point
    workflow.set_entry_point("intent_detection")

    # Add conditional edges
    workflow.add_conditional_edges(
        "intent_detection",
        route_after_intent,
        {
            "retrieval": "retrieval",
            "hitl_escalation": "hitl_escalation"
        }
    )

    workflow.add_edge("retrieval", "confidence_check")

    workflow.add_conditional_edges(
        "confidence_check",
        route_after_confidence,
        {
            "response_generation": "response_generation",
            "hitl_escalation": "hitl_escalation"
        }
    )

    workflow.add_edge("response_generation", "output")
    workflow.add_edge("hitl_escalation", "output")
    workflow.add_edge("output", END)

    return workflow.compile()


# Compile graph on import
support_graph = build_support_graph()
logger.info("LangGraph workflow compiled successfully")
