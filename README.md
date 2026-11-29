# RetailMind AI ? Enterprise Retail Intelligence Platform

## 35-Day Milestone Roadmap & Audit Trail

| Phase | Days | Focus Area | Status |
| :--- | :---: | :--- | :--- |
| **Phase 1** | Days 01?04 | Classical ML | Complete |
| **Phase 2** | Days 05?08 | Deep Learning & Vision | Complete |
| **Phase 3** | Days 09?20 | Time-Series & GenAI | In Progress |
| **Phase 4** | Days 21?35 | MLOps | Upcoming |

---

## Phase 3 Ledger

| Day | Focus | Key Deliverable | Status |
| :--- | :--- | :--- | :--- |
| **09** | RNN / LSTM | Demand Forecast | Complete |
| **10** | Seq2Seq | Multi-Horizon Forecast | Complete |
| **11** | DCGAN | Synthetic Catalog Balancer | Complete |
| **12** | Classical NLP | TF-IDF + MultinomialNB Sentiment & Ticket Router | Complete |
| **14** | LLM Apps | Review Theme Summarizer & Initial Support Chatbot (Replaced Day 19) | Complete |
| **15** | Diffusion | On-Brand Marketing Imagery Generator (`stable-diffusion-v1-5`) | Complete |
| **16** | Img2Img & Video | Catalog Image Variations Sweep & Short Promo Clip Generator | Complete |
| **17** | TTS & CLIP | Voice Support Replies & Multimodal (Text + Image) Catalog Search | Complete |
| **18** | RAG Foundations | Product & Policy Vector DB (`all-MiniLM-L6-v2` + Persisted Index) | Complete |
| **19** | RAG Pipeline | Source-Cited Grounded Q&A Assistant & Hallucination Guardrails | Complete |

---

## Day 19: RAG Pipeline ? Grounded Q&A & Hallucination Guardrails

| Component | Architecture & Controls | Verification & Guardrails | Status |
| :--- | :--- | :--- | :--- |
| **Grounded RAG Chain** (`src/rag/rag_assistant.py`) | LangChain LCEL Runnable + Day 18 Vector Store + LLM API (`OPENAI_API_KEY`) | Enforces `[CHUNK_ID]` source citations and returns full `supporting_passages` for staff audit | Active Production |
| **Abstention Guardrail** (`min_score=0.18`) | Similarity score threshold + strict refusal prompt template | Refuses to guess or fabricate policies when retrieved context is below threshold | Active Production |

### Why Day 19 Replaced the Day 14 Static Chatbot
* **Dynamic Knowledge Retrieval**: Instead of relying on a hard-coded prompt string, `RetailRAGAssistant` retrieves top-$k$ passages directly from the persisted `models/vector_db/` index and attaches verifiable chunk IDs to every response.
* **Zero-Hallucination Refusal**: Tested against out-of-scope queries (e.g., unsupported payment or delivery methods), abstaining cleanly when cosine similarity falls below `0.18`.
