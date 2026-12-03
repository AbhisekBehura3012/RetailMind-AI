# RetailMind AI — Enterprise Retail Intelligence Platform

## 35-Day Milestone Roadmap & Audit Trail

| Phase | Days | Focus Area | Status |
| :--- | :---: | :--- | :--- |
| **Phase 1** | Days 01–04 | Classical ML | Complete |
| **Phase 2** | Days 05–08 | Deep Learning & Vision | Complete |
| **Phase 3** | Days 09–20 | Time-Series & GenAI | Complete |
| **Phase 4** | Days 21–35 | MLOps & Agentic Workflows | In Progress |

---

## Phase 4 Ledger

| Day | Focus | Key Deliverable | Status |
| :--- | :--- | :--- | :--- |
| **21** | AI Agents — Tool Use | Online Retail II Order/Inventory Tools + Hybrid RAG Action Agent | Complete |
| **22** | Multi-Agent Orchestration | LangGraph Supervisor + Order / Inventory / Support Agent Workflow | Complete |
| **23** | Fine-Tuning with LoRA | PEFT Low-Rank Retail Support Adapter (`r=8, alpha=16`) + Cost/Quality Audit | Complete |

---

## Day 23: Domain Adaptation with LoRA — Cost & Quality Trade-Off

| Model Tier | Brand Policy Accuracy | On-Brand Greeting Rate | Avg Latency | Cost / 1K Requests | Production Routing Role |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **LoRA-Tuned Compact Model** (`models/lora_retail_adapter/`) | **100.0%** | **100.0%** | **14 ms** | **$0.08** | Primary handler for routine support, care & policy replies |
| **Generic Cloud API Baseline** | 77.8% | 33.3% | 680 ms | $1.85 | Escalation tier for complex multi-hop agent & novel edge cases |
