import os
import re
import json
import urllib.request
from src.agents.retail_tools import (
    lookup_order_status,
    check_inventory_stock,
    get_langchain_tools,
    OPENAI_TOOL_SCHEMAS
)
from src.rag.advanced_rag import AdvancedHybridRAGAssistant


class RetailActionAgent:
    """Day 21 Tool-Using Agent connected to the Day 20 Hybrid Re-Ranked RAG Assistant."""

    def __init__(self, persist_dir: str = "models/vector_db", model: str = "gpt-4o-mini"):
        self.api_key = os.getenv("OPENAI_API_KEY", "").strip()
        self.base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        self.model = model
        self.rag_assistant = AdvancedHybridRAGAssistant(persist_dir=persist_dir, model=model)
        self.lc_tools = get_langchain_tools()
        self.tool_registry = {
            "lookup_order_status": lookup_order_status,
            "check_inventory_stock": check_inventory_stock
        }

    def _extract_tool_calls_offline(self, user_query: str) -> list[dict]:
        calls = []
        q_lower = user_query.lower()

        invoices = re.findall(r"\b\d{6}\b", user_query)
        for inv in dict.fromkeys(invoices):
            calls.append({"name": "lookup_order_status", "arguments": {"invoice_no": inv}})

        if not invoices and any(k in q_lower for k in ["order", "invoice", "tracking", "shipment"]):
            unknown_ids = re.findall(r"#([A-Za-z0-9-]+)", user_query)
            if unknown_ids:
                calls.append({"name": "lookup_order_status", "arguments": {"invoice_no": unknown_ids[0]}})

        skus = re.findall(r"\b(?:RM-[A-Z]{3}-\d{3}|\d{5}[A-Z]?)\b", user_query.upper())
        for sku in dict.fromkeys(skus):
            calls.append({"name": "check_inventory_stock", "arguments": {"product_query": sku}})

        if not skus and any(k in q_lower for k in ["stock", "inventory", "available", "in stock", "restock"]):
            product_keywords = [
                ("PULSE ANC EARBUDS", ["earbud", "earbuds", "anc"]),
                ("AEROFLEX ALL-WEATHER JACKET", ["jacket", "aeroflex"]),
                ("SMARTBREW PRO BLENDER", ["blender", "smartbrew"]),
                ("WHITE METAL LANTERN", ["lantern"]),
                ("WHITE HANGING HEART T-LIGHT HOLDER", ["heart", "t-light"]),
                ("ALARM CLOCK BAKELIKE PINK", ["alarm clock", "clock"])
            ]
            matched_any = False
            for canonical_name, kws in product_keywords:
                if any(kw in q_lower for kw in kws):
                    calls.append({"name": "check_inventory_stock", "arguments": {"product_query": canonical_name}})
                    matched_any = True
            if not matched_any:
                cleaned = re.sub(r"[^a-zA-Z0-9\s-]", "", user_query).strip()
                calls.append({"name": "check_inventory_stock", "arguments": {"product_query": cleaned[-35:]}})

        return calls

    def _call_openai_with_tools(self, messages: list[dict]) -> dict:
        url = f"{self.base_url}/chat/completions"
        payload = {
            "model": self.model,
            "messages": messages,
            "tools": OPENAI_TOOL_SCHEMAS,
            "tool_choice": "auto",
            "temperature": 0.0
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
            method="POST"
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _needs_policy_rag(self, user_query: str) -> bool:
        policy_triggers = [
            "return", "refund", "policy", "warranty", "exchange", "wash",
            "shipping", "express", "points", "rewards", "price adjustment"
        ]
        q_lower = user_query.lower()
        return any(t in q_lower for t in policy_triggers)

    @staticmethod
    def _format_tool_traces(traces: list[dict]) -> str:
        lines = []
        for t in traces:
            out = t["output"]
            if t["tool"] == "lookup_order_status":
                if out.get("found"):
                    item_list = ", ".join(f"{i['qty']}x {i['description']} ({i['stock_code']})" for i in out["items"])
                    lines.append(
                        f"Order #{out['invoice_no']} ({out['order_date']}): Status is '{out['status']}' via "
                        f"{out['carrier']} (Tracking: {out['tracking_id']}). Items: {item_list}."
                    )
                else:
                    lines.append(f"Order Lookup Notice: {out.get('message')}")
            elif t["tool"] == "check_inventory_stock":
                if out.get("found"):
                    eta = f" | Restock ETA: {out['restock_eta']}" if out.get("restock_eta") else ""
                    lines.append(
                        f"Inventory [{out['stock_code']} - {out['description']}]: {out['availability']} "
                        f"({out['in_stock']} units at {out['warehouse']}, ${out['unit_price']:.2f}{eta})."
                    )
                else:
                    lines.append(f"Inventory Lookup Notice: {out.get('message')}")
        return " ".join(lines)

    def run(self, user_query: str) -> dict:
        tool_traces = []
        rag_citations = []
        rag_answer = ""

        if self.api_key:
            try:
                messages = [
                    {
                        "role": "system",
                        "content": (
                            "You are the RetailMind Operational Agent. Use lookup_order_status for invoice queries "
                            "and check_inventory_stock for stock/SKU availability. Never guess order or stock numbers."
                        )
                    },
                    {"role": "user", "content": user_query}
                ]
                first_resp = self._call_openai_with_tools(messages)
                msg = first_resp["choices"][0]["message"]
                messages.append(msg)

                if msg.get("tool_calls"):
                    for tc in msg["tool_calls"]:
                        fn_name = tc["function"]["name"]
                        fn_args = json.loads(tc["function"]["arguments"])
                        fn_obj = self.tool_registry.get(fn_name)
                        result = fn_obj(**fn_args) if fn_obj else {"found": False, "message": "Unknown tool"}
                        tool_traces.append({"tool": fn_name, "args": fn_args, "output": result})
                        messages.append({
                            "role": "tool",
                            "tool_call_id": tc["id"],
                            "content": json.dumps(result)
                        })
                    second_resp = self._call_openai_with_tools(messages)
                    agent_summary = second_resp["choices"][0]["message"]["content"].strip()
                else:
                    agent_summary = msg.get("content", "").strip()
            except Exception:
                planned_calls = self._extract_tool_calls_offline(user_query)
                for call in planned_calls:
                    res = self.tool_registry[call["name"]](**call["arguments"])
                    tool_traces.append({"tool": call["name"], "args": call["arguments"], "output": res})
                agent_summary = self._format_tool_traces(tool_traces)
        else:
            planned_calls = self._extract_tool_calls_offline(user_query)
            for call in planned_calls:
                res = self.tool_registry[call["name"]](**call["arguments"])
                tool_traces.append({"tool": call["name"], "args": call["arguments"], "output": res})
            agent_summary = self._format_tool_traces(tool_traces)

        if self._needs_policy_rag(user_query) or not tool_traces:
            rag_res = self.rag_assistant.ask(user_query)
            if rag_res["grounded"]:
                rag_citations = rag_res["citations"]
                rag_answer = rag_res["answer"]

        parts = []
        if agent_summary:
            parts.append(agent_summary)
        if rag_answer:
            parts.append("Policy & Product Guidance: " + rag_answer)

        final_response = " | ".join(parts) if parts else (
            "I could not find a matching order, inventory item, or policy record for that request."
        )

        return {
            "query": user_query,
            "tools_invoked": [t["tool"] for t in tool_traces],
            "tool_traces": tool_traces,
            "rag_citations": rag_citations,
            "response": final_response
        }


if __name__ == "__main__":
    agent = RetailActionAgent()
    print("=== DAY 21 AI AGENT: MULTI-TOOL + RAG EXECUTION ===")
    queries = [
        "Check status for order 536370 and tell me if the Pink Alarm Clock (22728) is in stock.",
        "Can you check order 536381 and remind me of the return policy on the Pulse ANC Earbuds?",
        "What is the status of order #999999 and stock for SKU RM-NONEXISTENT?"
    ]
    for idx, q in enumerate(queries, start=1):
        result = agent.run(q)
        print(f"Q{idx}: {result['query']}")
        print(f"Tools Called : {result['tools_invoked']} | RAG Citations: {result['rag_citations']}")
        print(f"Agent Reply  : {result['response']}")
        print("-" * 75)
