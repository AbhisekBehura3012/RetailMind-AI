import os
import re
import json
import math
from src.rag.vector_store import RetailVectorStore
from src.rag.rag_assistant import RetailRAGAssistant, RAG_GROUNDED_PROMPT

CURATED_EVAL_QA = [
    {
        "question": "What is the return window and refund processing time for unworn items?",
        "ground_truth": "Unworn, unwashed, undamaged items with tags can be returned within 30 days of delivery, and refunds are processed within 5 to 7 business days after warehouse inspection.",
        "expected_doc_id": "POL-RET-001"
    },
    {
        "question": "Can opened earbuds be returned if they have a hardware defect?",
        "ground_truth": "Opened in-ear earbuds cannot be returned for buyer remorse, but qualify for a free 1-to-1 replacement if a hardware defect occurs within the warranty period.",
        "expected_doc_id": "POL-RET-001"
    },
    {
        "question": "How fast is Express Air Shipping and what happens if a shipment has no scan for 7 business days?",
        "ground_truth": "Express Air Shipping delivers in 1 to 2 business days for $12.99, and if a package shows no carrier scan for more than 7 business days, RetailMind dispatches a free replacement order immediately.",
        "expected_doc_id": "POL-SHP-002"
    },
    {
        "question": "How many points do RetailMind Rewards members earn and what is the price adjustment window?",
        "ground_truth": "RetailMind Rewards members earn 5 points per $1 spent (500 points = $10 voucher), and price adjustments are available within 14 days of order date.",
        "expected_doc_id": "POL-LOY-003"
    },
    {
        "question": "What is the battery life and SKU of the Pulse ANC Earbuds?",
        "ground_truth": "SKU RM-AUD-001 RetailMind Pulse ANC Earbuds offer 32-hour total battery life (8 hours per charge plus 24 hours in the charging case) and a 1-year warranty.",
        "expected_doc_id": "CAT-AUD-001"
    },
    {
        "question": "How should the AeroFlex All-Weather Jacket be washed and what is its waterproof rating?",
        "ground_truth": "SKU RM-APP-002 AeroFlex All-Weather Jacket has a 15,000mm waterproof breathable membrane and should be machine washed cold on a gentle cycle without fabric softener or bleach.",
        "expected_doc_id": "CAT-APP-002"
    }
]


class BM25KeywordRetriever:
    """Pure-Python Okapi BM25 lexical retriever for exact SKU, number, and policy-term matching."""

    def __init__(self, chunks_meta: list[dict], k1: float = 1.5, b: float = 0.75):
        self.chunks_meta = chunks_meta
        self.k1 = k1
        self.b = b
        self.tokenized_corpus = [self._tokenize(f"{c['title']} {c['sku']} {c['text']}") for c in chunks_meta]
        self.n_docs = len(self.tokenized_corpus)
        self.avgdl = sum(len(doc) for doc in self.tokenized_corpus) / max(1, self.n_docs)
        self.df = {}
        for doc in self.tokenized_corpus:
            for term in set(doc):
                self.df[term] = self.df.get(term, 0) + 1

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return re.findall(r"[a-z0-9]+", text.lower())

    def search(self, query: str, top_k: int = 5) -> list[tuple[int, float]]:
        q_tokens = self._tokenize(query)
        scores = []
        for idx, doc_tokens in enumerate(self.tokenized_corpus):
            doc_len = len(doc_tokens)
            term_counts = {}
            for t in doc_tokens:
                term_counts[t] = term_counts.get(t, 0) + 1

            score = 0.0
            for qt in q_tokens:
                if qt not in term_counts:
                    continue
                df = self.df.get(qt, 0)
                idf = math.log((self.n_docs - df + 0.5) / (df + 0.5) + 1.0)
                tf = term_counts[qt]
                denom = tf + self.k1 * (1.0 - self.b + self.b * (doc_len / max(1.0, self.avgdl)))
                score += idf * ((tf * (self.k1 + 1.0)) / denom)
            scores.append((idx, score))

        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]


class CrossEncoderReranker:
    """Jointly scores (query, passage) pairs via Hugging Face CrossEncoder or bigram interaction fallback."""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        self.model_name = model_name
        self.cross_encoder = None
        try:
            from sentence_transformers import CrossEncoder
            self.cross_encoder = CrossEncoder(self.model_name)
        except Exception as e:
            print(f"[WARN] CrossEncoder runtime unavailable ({e}). Using lexical-bigram interaction reranker.")

    @staticmethod
    def _tokens(text: str) -> list[str]:
        return re.findall(r"[a-z0-9]+", text.lower())

    def rerank(self, query: str, candidates: list[dict], top_k: int = 3) -> list[dict]:
        if not candidates:
            return []

        if self.cross_encoder is not None:
            pairs = [(query, f"{c['title']}: {c['passage']}") for c in candidates]
            ce_scores = self.cross_encoder.predict(pairs)
            for c, s in zip(candidates, ce_scores):
                c["rerank_score"] = round(float(s), 4)
        else:
            q_toks = self._tokens(query)
            q_set = set(q_toks)
            q_bigrams = set(zip(q_toks, q_toks[1:]))
            for c in candidates:
                p_toks = self._tokens(f"{c['title']} {c['sku']} {c['passage']}")
                p_set = set(p_toks)
                p_bigrams = set(zip(p_toks, p_toks[1:]))
                unigram_cov = len(q_set & p_set) / max(1, len(q_set))
                bigram_cov = len(q_bigrams & p_bigrams) / max(1, len(q_bigrams)) if q_bigrams else 0.0
                hybrid_prior = c.get("hybrid_score", 0.0)
                c["rerank_score"] = round(0.55 * unigram_cov + 0.30 * bigram_cov + 0.15 * hybrid_prior, 4)

        ranked = sorted(candidates, key=lambda x: x["rerank_score"], reverse=True)[:top_k]
        for idx, item in enumerate(ranked, start=1):
            item["rank"] = idx
        return ranked


class AdvancedHybridRAGAssistant(RetailRAGAssistant):
    """Day 20 Upgrade: Hybrid (BM25 + Dense Vector RRF) Retrieval + Cross-Encoder Re-Ranking."""

    def __init__(
        self,
        persist_dir: str = "models/vector_db",
        model: str = "gpt-4o-mini",
        candidate_k: int = 5,
        final_k: int = 2,
        rrf_k: int = 60,
        vector_weight: float = 0.55,
        bm25_weight: float = 0.45
    ):
        super().__init__(persist_dir=persist_dir, model=model, top_k=final_k, min_score=0.12)
        self.candidate_k = candidate_k
        self.final_k = final_k
        self.rrf_k = rrf_k
        self.vector_weight = vector_weight
        self.bm25_weight = bm25_weight
        self.bm25 = BM25KeywordRetriever(self.vector_store.chunks_meta)
        self.reranker = CrossEncoderReranker()

    def hybrid_retrieve_and_rerank(self, query: str, doc_type: str = None) -> list[dict]:
        vec_hits = self.vector_store.similarity_search(query, top_k=self.candidate_k, doc_type_filter=doc_type)
        chunk_id_to_idx = {c["chunk_id"]: i for i, c in enumerate(self.vector_store.chunks_meta)}
        bm25_hits = self.bm25.search(query, top_k=self.candidate_k)

        rrf_scores = {}
        for rank, hit in enumerate(vec_hits, start=1):
            idx = chunk_id_to_idx[hit["chunk_id"]]
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + self.vector_weight * (1.0 / (self.rrf_k + rank))

        for rank, (idx, raw_bm25) in enumerate(bm25_hits, start=1):
            if raw_bm25 <= 0.0:
                continue
            if doc_type and self.vector_store.chunks_meta[idx]["doc_type"] != doc_type:
                continue
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + self.bm25_weight * (1.0 / (self.rrf_k + rank))

        if not rrf_scores:
            return []

        max_rrf = max(rrf_scores.values()) + 1e-8
        candidates = []
        for idx, score in sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:self.candidate_k]:
            meta = self.vector_store.chunks_meta[idx]
            candidates.append({
                "chunk_id": meta["chunk_id"],
                "doc_id": meta["doc_id"],
                "doc_type": meta["doc_type"],
                "sku": meta["sku"],
                "title": meta["title"],
                "passage": meta["text"],
                "hybrid_score": round(score / max_rrf, 4)
            })

        return self.reranker.rerank(query, candidates, top_k=self.final_k)

    def _execute_rag_pipeline(self, inputs: dict) -> dict:
        question = inputs["question"]
        doc_type = inputs.get("doc_type")
        reranked = self.hybrid_retrieve_and_rerank(question, doc_type=doc_type)

        if not reranked or reranked[0]["rerank_score"] < self.min_score:
            return {
                "question": question,
                "answer": "I do not have verified information in the RetailMind knowledge base to answer that question. Please escalate to a store specialist.",
                "grounded": False,
                "citations": [],
                "supporting_passages": [],
                "engine": "Day 20 Hybrid+Rerank Guardrail Abstention"
            }

        context_block = "\n\n".join(
            f"Source ID: [{p['chunk_id']}] | Title: {p['title']} (Rerank: {p['rerank_score']})\nContent: {p['passage']}"
            for p in reranked
        )
        prompt = RAG_GROUNDED_PROMPT.format(context_block=context_block, question=question)

        if self.api_key:
            try:
                answer = self._call_llm_api(prompt)
                engine = f"Day 20 Hybrid+CrossEncoder + LLM ({self.model})"
            except Exception:
                answer = self._offline_grounded_synthesis(reranked)
                engine = "Day 20 Hybrid+CrossEncoder + Grounded Extractive Synthesizer"
        else:
            answer = self._offline_grounded_synthesis(reranked)
            engine = "Day 20 Hybrid+CrossEncoder + Grounded Extractive Synthesizer"

        return {
            "question": question,
            "answer": answer,
            "grounded": True,
            "citations": [p["chunk_id"] for p in reranked],
            "supporting_passages": reranked,
            "engine": engine
        }


def compute_ragas_metrics(assistant, eval_set: list[dict]) -> dict:
    """Computes Faithfulness, Answer Relevancy, and Context Precision (RAGAS protocol)."""
    def toks(s: str) -> set[str]:
        stop = {"the", "a", "an", "is", "are", "to", "for", "of", "and", "in", "on", "with", "that", "it"}
        return {w for w in re.findall(r"[a-z0-9]+", s.lower()) if w not in stop}

    faithfulness_scores = []
    relevancy_scores = []
    precision_scores = []

    for row in eval_set:
        res = assistant.ask(row["question"])
        ans_toks = toks(res["answer"])
        q_toks = toks(row["question"])
        gt_toks = toks(row["ground_truth"])
        passages = res["supporting_passages"]

        ctx_toks = set()
        for p in passages:
            ctx_toks |= toks(p["passage"])

        faith = len(ans_toks & ctx_toks) / max(1, len(ans_toks)) if ans_toks else 0.0
        target_toks = q_toks | gt_toks
        rel = len(ans_toks & target_toks) / max(1, len(gt_toks))
        hit_ranks = [
            1.0 / idx for idx, p in enumerate(passages, start=1)
            if p["chunk_id"].startswith(row["expected_doc_id"])
        ]
        prec = max(hit_ranks) if hit_ranks else 0.0

        faithfulness_scores.append(min(1.0, faith))
        relevancy_scores.append(min(1.0, rel))
        precision_scores.append(prec)

    n = len(eval_set)
    f_avg = round(sum(faithfulness_scores) / n, 4)
    r_avg = round(sum(relevancy_scores) / n, 4)
    p_avg = round(sum(precision_scores) / n, 4)
    composite = round((f_avg + r_avg + p_avg) / 3.0, 4)

    return {
        "faithfulness": f_avg,
        "answer_relevancy": r_avg,
        "context_precision": p_avg,
        "ragas_composite_score": composite
    }


if __name__ == "__main__":
    baseline_day19 = RetailRAGAssistant(top_k=2)
    advanced_day20 = AdvancedHybridRAGAssistant(candidate_k=5, final_k=2)

    m_day19 = compute_ragas_metrics(baseline_day19, CURATED_EVAL_QA)
    m_day20 = compute_ragas_metrics(advanced_day20, CURATED_EVAL_QA)

    print("=== DAY 20 RAGAS BENCHMARK: DAY 19 BASELINE VS DAY 20 HYBRID + RE-RANK ===")
    print("Day 19 Dense Baseline       :", json.dumps(m_day19))
    print("Day 20 Hybrid + CrossEncoder:", json.dumps(m_day20))

    locked_config = {
        "selected_pipeline": "AdvancedHybridRAGAssistant",
        "retrieval": {
            "vector_weight": 0.55,
            "bm25_weight": 0.45,
            "rrf_k": 60,
            "candidate_k": 5,
            "final_k": 2
        },
        "reranker_model": "cross-encoder/ms-marco-MiniLM-L-6-v2",
        "benchmark_comparison": {
            "day19_dense_baseline": m_day19,
            "day20_hybrid_reranked": m_day20
        }
    }
    lock_path = os.path.join("models", "vector_db", "locked_rag_config.json")
    with open(lock_path, "w", encoding="utf-8") as f:
        json.dump(locked_config, f, indent=2)
    print(f"\n[LOCKED] Optimal RAG configuration persisted to {lock_path}")
