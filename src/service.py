from src.assistant.llm_assistant import ReviewThemeSummarizer
from src.assistant.lora_adapter import RetailLoRAAdapterModel
from src.creative.marketing_generator import MarketingImageGenerator
from src.creative.variation_video_studio import VariationAndVideoStudio
from src.multimodal.voice_and_clip import TTSVoiceEngine, CLIPMultimodalSearch
from src.rag.vector_store import RetailVectorStore
from src.rag.advanced_rag import AdvancedHybridRAGAssistant
from src.agents.action_agent import RetailActionAgent
from src.agents.multi_agent_graph import MultiAgentRetailWorkflow


class RetailMindPlatformService:
    """Unified Enterprise Platform Service (Day 23: LoRA Domain-Adapted Model + Multi-Agent RAG)."""

    def __init__(self):
        self.summarizer = ReviewThemeSummarizer()
        self.lora_responder = RetailLoRAAdapterModel()
        if not self.lora_responder.load_adapters():
            self.lora_responder.train_lora_adapters()
        self.creative_studio = MarketingImageGenerator()
        self.variation_studio = VariationAndVideoStudio()
        self.voice_engine = TTSVoiceEngine()
        self.multimodal_search = CLIPMultimodalSearch()
        self.vector_store = RetailVectorStore()
        if not self.vector_store.load():
            self.vector_store.build_and_persist()
        self.rag_assistant = AdvancedHybridRAGAssistant()
        self.action_agent = RetailActionAgent()
        self.multi_agent_workflow = MultiAgentRetailWorkflow()

    def generate_on_brand_reply(self, customer_query: str) -> dict:
        return self.lora_responder.generate_brand_reply(customer_query)

    def handle_customer_request(self, query: str) -> dict:
        return self.multi_agent_workflow.invoke(query)

    def ask_grounded_assistant(self, question: str, doc_type: str = None) -> dict:
        return self.rag_assistant.ask(question, doc_type=doc_type)


if __name__ == "__main__":
    service = RetailMindPlatformService()
    print("[ACTIVE SERVICE] RetailMind AI — Day 23 LoRA Domain Adapter Live")
    out = service.generate_on_brand_reply("Can I return unworn shoes after 18 days?")
    print("Routing :", out["routing_tier"], "| Confidence:", out["confidence"])
    print("Reply   :", out["response"])
