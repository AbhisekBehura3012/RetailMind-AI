from src.assistant.llm_assistant import ReviewThemeSummarizer
from src.creative.marketing_generator import MarketingImageGenerator
from src.creative.variation_video_studio import VariationAndVideoStudio
from src.multimodal.voice_and_clip import TTSVoiceEngine, CLIPMultimodalSearch
from src.rag.vector_store import RetailVectorStore
from src.rag.advanced_rag import AdvancedHybridRAGAssistant
from src.agents.action_agent import RetailActionAgent


class RetailMindPlatformService:
    """Unified Enterprise Platform Service (Day 21: Tool-Using Operational Agent + Hybrid RAG)."""

    def __init__(self):
        self.summarizer = ReviewThemeSummarizer()
        self.creative_studio = MarketingImageGenerator()
        self.variation_studio = VariationAndVideoStudio()
        self.voice_engine = TTSVoiceEngine()
        self.multimodal_search = CLIPMultimodalSearch()
        self.vector_store = RetailVectorStore()
        if not self.vector_store.load():
            self.vector_store.build_and_persist()
        self.rag_assistant = AdvancedHybridRAGAssistant()
        self.action_agent = RetailActionAgent()

    def handle_customer_request(self, query: str) -> dict:
        return self.action_agent.run(query)

    def ask_grounded_assistant(self, question: str, doc_type: str = None) -> dict:
        return self.rag_assistant.ask(question, doc_type=doc_type)

    def ask_support_with_voice(self, question: str) -> dict:
        agent_res = self.action_agent.run(question)
        audio_meta = self.voice_engine.speak_reply(agent_res["response"], tag="agent_voice")
        return {
            **agent_res,
            "audio_path": audio_meta["audio_path"],
            "tts_engine": audio_meta["engine"]
        }


if __name__ == "__main__":
    service = RetailMindPlatformService()
    print("[ACTIVE SERVICE] RetailMind AI ? Phase 4 Started (Day 21 Tool-Using Action Agent Live)")
    out = service.handle_customer_request(
        "Where is order 536381, is RM-AUD-001 in stock, and what is your 30-day return policy?"
    )
    print("Query        :", out["query"])
    print("Tools Called :", out["tools_invoked"])
    print("RAG Citations:", out["rag_citations"])
    print("Response     :", out["response"])
