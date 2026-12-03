import re
from typing import TypedDict
from src.agents.retail_tools import lookup_order_status, check_inventory_stock
from src.rag.advanced_rag import AdvancedHybridRAGAssistant


class RetailAgentState(TypedDict):
    query: str
    pending_tasks: list[str]
    completed_agents: list[str]
    handoff_skus: list[str]
    order_results: list[dict]
    inventory_results: list[dict]
    support_result: dict
    citations: list[str]
    handoff_log: list[str]
    next_agent: str
    final_response: str


class MultiAgentRetailWorkflow:
    """Day 22 Milestone: Supervisor-orchestrated multi-agent workflow (Order + Inventory + Support RAG)."""

    def __init__(self, persist_dir: str = "models/vector_db"):
        self.rag_assistant = AdvancedHybridRAGAssistant(persist_dir=persist_dir)
        self.compiled_graph = self._build_langgraph()

    def _plan_initial_tasks(self, query: str) -> list[str]:
        q_lower = query.lower()
        tasks = []
        if re.search(r"\b\d{6}\b", query) or any(w in q_lower for w in ["order", "invoice", "tracking", "shipment"]):
            tasks.append("order_agent")
        if re.search(r"\b(?:RM-[A-Z]{3}-\d{3}|\d{5}[A-Z]?)\b", query.upper()) or any(
            w in q_lower for w in ["stock", "inventory", "available", "in stock", "restock"]
        ):
            tasks.append("inventory_agent")
        if any(
            w in q_lower
            for w in ["return", "refund", "policy", "warranty", "exchange", "wash", "shipping", "points", "rewards", "battery"]
        ) or not tasks:
            tasks.append("support_agent")
        return tasks

    def supervisor_node(self, state: RetailAgentState) -> dict:
        pending = list(state.get("pending_tasks", []))
        completed = list(state.get("completed_agents", []))
        log = list(state.get("handoff_log", []))

        if not completed and not pending:
            pending = self._plan_initial_tasks(state["query"])
            log.append(f"Supervisor planned workflow queue: {pending}")

        while pending and pending[0] in completed:
            pending.pop(0)

        if pending:
            target = pending[0]
            log.append(f"Supervisor routing -> {target}")
            return {"pending_tasks": pending, "next_agent": target, "handoff_log": log}

        log.append("Supervisor: all specialist tasks complete -> synthesize_response")
        return {"pending_tasks": [], "next_agent": "synthesizer", "handoff_log": log}

    def order_agent_node(self, state: RetailAgentState) -> dict:
        query = state["query"]
        invoices = list(dict.fromkeys(re.findall(r"\b\d{6}\b", query)))
        if not invoices:
            hash_ids = re.findall(r"#([A-Za-z0-9-]+)", query)
            invoices = hash_ids if hash_ids else ["UNKNOWN"]

        order_results = []
        handoff_skus = list(state.get("handoff_skus", []))
        pending = [t for t in state.get("pending_tasks", []) if t != "order_agent"]
        completed = list(state.get("completed_agents", [])) + ["order_agent"]
        log = list(state.get("handoff_log", []))

        for inv in invoices:
            res = lookup_order_status(inv)
            order_results.append(res)
            if res.get("found") and res.get("status") == "Processing":
                for item in res.get("items", []):
                    sku = item["stock_code"]
                    if sku not in handoff_skus:
                        handoff_skus.append(sku)
                if "inventory_agent" not in completed and "inventory_agent" not in pending:
                    pending.insert(0, "inventory_agent")
                    log.append(f"OrderAgent hand-off -> inventory_agent (Processing order #{inv}: {handoff_skus})")

        return {
            "order_results": order_results,
            "handoff_skus": handoff_skus,
            "pending_tasks": pending,
            "completed_agents": completed,
            "handoff_log": log
        }

    def inventory_agent_node(self, state: RetailAgentState) -> dict:
        query = state["query"]
        explicit_skus = re.findall(r"\b(?:RM-[A-Z]{3}-\d{3}|\d{5}[A-Z]?)\b", query.upper())
        targets = list(dict.fromkeys(explicit_skus + state.get("handoff_skus", [])))

        if not targets:
            q_lower = query.lower()
            keyword_map = [
                ("PULSE ANC EARBUDS", ["earbud", "anc"]),
                ("AEROFLEX ALL-WEATHER JACKET", ["jacket", "aeroflex"]),
                ("SMARTBREW PRO BLENDER", ["blender", "smartbrew"]),
                ("WHITE METAL LANTERN", ["lantern"]),
                ("ALARM CLOCK BAKELIKE PINK", ["alarm clock", "clock"])
            ]
            for label, kws in keyword_map:
                if any(k in q_lower for k in kws):
                    targets.append(label)
            if not targets:
                targets.append(query[-30:])

        inv_results = [check_inventory_stock(t) for t in targets]
        pending = [t for t in state.get("pending_tasks", []) if t != "inventory_agent"]
        completed = list(state.get("completed_agents", [])) + ["inventory_agent"]
        log = list(state.get("handoff_log", []))
        log.append(f"InventoryAgent checked {len(inv_results)} SKU(s): {targets}")

        return {
            "inventory_results": inv_results,
            "pending_tasks": pending,
            "completed_agents": completed,
            "handoff_log": log
        }

    def support_agent_node(self, state: RetailAgentState) -> dict:
        rag_res = self.rag_assistant.ask(state["query"])
        pending = [t for t in state.get("pending_tasks", []) if t != "support_agent"]
        completed = list(state.get("completed_agents", [])) + ["support_agent"]
        log = list(state.get("handoff_log", []))
        log.append(f"SupportAgent retrieved {len(rag_res.get('citations', []))} grounded citation(s)")

        return {
            "support_result": rag_res,
            "citations": rag_res.get("citations", []),
            "pending_tasks": pending,
            "completed_agents": completed,
            "handoff_log": log
        }

    def synthesizer_node(self, state: RetailAgentState) -> dict:
        sections = []
        for o in state.get("order_results", []):
            if o.get("found"):
                items_str = ", ".join(f"{i['qty']}x {i['description']} ({i['stock_code']})" for i in o["items"])
                sections.append(
                    f"[Order #{o['invoice_no']}] Status: {o['status']} via {o['carrier']} "
                    f"(Tracking: {o['tracking_id']}) | Items: {items_str}"
                )
            else:
                sections.append(f"[Order Lookup] {o.get('message')}")

        for inv in state.get("inventory_results", []):
            if inv.get("found"):
                eta = f" | Restock ETA: {inv['restock_eta']}" if inv.get("restock_eta") else ""
                sections.append(
                    f"[Inventory {inv['stock_code']}] {inv['description']}: {inv['availability']} "
                    f"({inv['in_stock']} units in {inv['warehouse']}, ${inv['unit_price']:.2f}{eta})"
                )
            else:
                sections.append(f"[Inventory Lookup] {inv.get('message')}")

        sup = state.get("support_result", {})
        if sup and sup.get("grounded"):
            sections.append(f"[Policy & Product Support] {sup['answer']}")

        final_text = " | ".join(sections) if sections else (
            "Unable to resolve request across Order, Inventory, or Policy agents."
        )
        return {"final_response": final_text}

    def _build_langgraph(self):
        try:
            from langgraph.graph import StateGraph, END

            workflow = StateGraph(RetailAgentState)
            workflow.add_node("supervisor", self.supervisor_node)
            workflow.add_node("order_agent", self.order_agent_node)
            workflow.add_node("inventory_agent", self.inventory_agent_node)
            workflow.add_node("support_agent", self.support_agent_node)
            workflow.add_node("synthesizer", self.synthesizer_node)

            workflow.set_entry_point("supervisor")
            workflow.add_conditional_edges(
                "supervisor",
                lambda s: s["next_agent"],
                {
                    "order_agent": "order_agent",
                    "inventory_agent": "inventory_agent",
                    "support_agent": "support_agent",
                    "synthesizer": "synthesizer"
                }
            )
            workflow.add_edge("order_agent", "supervisor")
            workflow.add_edge("inventory_agent", "supervisor")
            workflow.add_edge("support_agent", "supervisor")
            workflow.add_edge("synthesizer", END)
            return workflow.compile()
        except Exception:
            return None

    def invoke(self, query: str) -> dict:
        initial_state: RetailAgentState = {
            "query": query,
            "pending_tasks": [],
            "completed_agents": [],
            "handoff_skus": [],
            "order_results": [],
            "inventory_results": [],
            "support_result": {},
            "citations": [],
            "handoff_log": [],
            "next_agent": "supervisor",
            "final_response": ""
        }

        if self.compiled_graph is not None:
            final_state = self.compiled_graph.invoke(initial_state)
            engine = "LangGraph StateGraph Supervisor"
        else:
            state = dict(initial_state)
            for _ in range(10):
                state.update(self.supervisor_node(state))
                nxt = state["next_agent"]
                if nxt == "order_agent":
                    state.update(self.order_agent_node(state))
                elif nxt == "inventory_agent":
                    state.update(self.inventory_agent_node(state))
                elif nxt == "support_agent":
                    state.update(self.support_agent_node(state))
                elif nxt == "synthesizer":
                    state.update(self.synthesizer_node(state))
                    break
            final_state = state
            engine = "Deterministic Supervisor State-Machine Graph"

        return {
            "query": query,
            "engine": engine,
            "agents_executed": final_state["completed_agents"],
            "handoff_log": final_state["handoff_log"],
            "citations": final_state["citations"],
            "response": final_state["final_response"]
        }


if __name__ == "__main__":
    orchestrator = MultiAgentRetailWorkflow()
    print("=== DAY 22 MULTI-AGENT ORCHESTRATION MILESTONE ===")
    test_scenarios = [
        "Order 536381 is still processing—check its line-item stock availability and tell me your 30-day return policy.",
        "Track order 536370 and check if SmartBrew Pro Blender (RM-KIT-003) is available in stock."
    ]
    for idx, q in enumerate(test_scenarios, start=1):
        out = orchestrator.invoke(q)
        print(f"\nScenario {idx}: {out['query']}")
        print(f"Engine     : {out['engine']}")
        print(f"Agents Run : {out['agents_executed']}")
        print("Handoff Log:", out["handoff_log"])
        print(f"Citations  : {out['citations']}")
        print(f"Response   : {out['response']}")
