import os
import json
import urllib.request
from src.rag.vector_store import RetailVectorStore

RAG_GROUNDED_PROMPT = """You are the RetailMind Store AI Assistant for customers and retail staff.
Answer the user's question using ONLY the Retrieved Knowledge Base Passages below.

STRICT GROUNDING RULES:
1. Cite exact source IDs in square brackets (e.g., [POL-RET-001_C1]) after every factual statement.
2. Do NOT use outside knowledge, assumptions, or unstated policies.
3. If the Retrieved Knowledge Base Passages do not contain enough information to answer the question, respond ONLY with:
   "I do not have verified information in the RetailMind knowledge base to answer that question. Please escalate to a store specialist."

=== RETRIEVED KNOWLEDGE BASE PASSAGES ===
{context_block}
=========================================

Customer / Staff Question: {question}
Grounded Answer with Citations:"""


class RetailRAGAssistant:
    """Retrieval-Augmented Generation assistant backed by the Day 18 persisted vector store."""

    def __init__(
        self,
        persist_dir: str = "models/vector_db",
        model: str = "gpt-4o-mini",
        top_k: int = 3,
        min_score: float = 0.18
    ):
        self.vector_store = RetailVectorStore(persist_dir=persist_dir)
        if not self.vector_store.load():
            self.vector_store.build_and_persist()

        self.api_key = os.getenv("OPENAI_API_KEY", "").strip()
        self.base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        self.model = model
        self.top_k = top_k
        self.min_score = min_score
        self.history = []
        self.lc_chain = self._build_langchain_runnable()

    def _build_langchain_runnable(self):
        try:
            from langchain_core.runnables import RunnableLambda
            return RunnableLambda(self._execute_rag_pipeline)
        except Exception:
            return None

    def _format_context(self, passages: list[dict]) -> str:
        lines = []
        for p in passages:
            lines.append(
                f"Source ID: [{p['chunk_id']}] | Type: {p['doc_type']} | SKU: {p['sku']} | "
                f"Title: {p['title']} (Relevance: {p['score']})\n"
                f"Content: {p['passage']}"
            )
        return "\n\n".join(lines)

    def _call_llm_api(self, prompt: str) -> str:
        url = f"{self.base_url}/chat/completions"
        messages = [
            {"role": "system", "content": "You are a strictly grounded retail RAG assistant. Never fabricate facts outside provided sources."},
            *self.history[-4:],
            {"role": "user", "content": prompt}
        ]
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": 300
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}"
            },
            method="POST"
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return data["choices"][0]["message"]["content"].strip()

    def _offline_grounded_synthesis(self, passages: list[dict]) -> str:
        cited_sentences = []
        for p in passages[:2]:
            cited_sentences.append(f"{p['passage']} [{p['chunk_id']}]")
        return "Based on our verified store records: " + " ".join(cited_sentences)

    def _execute_rag_pipeline(self, inputs: dict) -> dict:
        question = inputs["question"]
        doc_type = inputs.get("doc_type")
        retrieved = self.vector_store.similarity_search(
            question,
            top_k=self.top_k,
            doc_type_filter=doc_type
        )
        relevant = [r for r in retrieved if r["score"] >= self.min_score]

        if not relevant:
            refusal = (
                "I do not have verified information in the RetailMind knowledge base to answer that question. "
                "Please escalate to a store specialist."
            )
            return {
                "question": question,
                "answer": refusal,
                "grounded": False,
                "citations": [],
                "supporting_passages": [],
                "engine": "Guardrail Abstention (No Relevant Context Above Threshold)"
            }

        context_block = self._format_context(relevant)
        prompt = RAG_GROUNDED_PROMPT.format(
            context_block=context_block,
            question=question
        )

        if self.api_key:
            try:
                answer = self._call_llm_api(prompt)
                engine = f"LangChain RAG + LLM API ({self.model})"
            except Exception as e:
                answer = self._offline_grounded_synthesis(relevant)
                engine = f"LangChain RAG + Extractive Citation Fallback (API Error: {e})"
        else:
            answer = self._offline_grounded_synthesis(relevant)
            engine = "LangChain RAG + Extractive Citation Synthesizer (Offline Grounded Mode)"

        self.history.append({"role": "user", "content": question})
        self.history.append({"role": "assistant", "content": answer})

        return {
            "question": question,
            "answer": answer,
            "grounded": True,
            "citations": [p["chunk_id"] for p in relevant],
            "supporting_passages": relevant,
            "engine": engine
        }

    def ask(self, question: str, doc_type: str = None) -> dict:
        payload = {"question": question, "doc_type": doc_type}
        if self.lc_chain is not None:
            return self.lc_chain.invoke(payload)
        return self._execute_rag_pipeline(payload)


if __name__ == "__main__":
    rag = RetailRAGAssistant()
    print("=== DAY 19 GROUNDED RAG ASSISTANT EVALUATION ===\n")

    test_questions = [
        "Can a customer return opened Pulse ANC Earbuds if they stop working?",
        "How do I wash the AeroFlex All-Weather Jacket and what is its warranty?",
        "Do you offer same-day drone delivery or cryptocurrency payments?"
    ]

    for idx, q in enumerate(test_questions, start=1):
        res = rag.ask(q)
        print(f"Q{idx}: {res['question']}")
        print(f"Grounded : {res['grounded']} | Citations: {res['citations']}")
        print(f"Answer   : {res['answer']}")
        if res["supporting_passages"]:
            top_p = res["supporting_passages"][0]
            print(f"Top Proof: [{top_p['chunk_id']}] (score={top_p['score']}) -> {top_p['passage'][:95]}...")
        print("-" * 75)
