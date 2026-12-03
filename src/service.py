from src.assistant.llm_assistant import ReviewThemeSummarizer
from src.creative.marketing_generator import MarketingImageGenerator
from src.creative.variation_video_studio import VariationAndVideoStudio
from src.multimodal.voice_and_clip import TTSVoiceEngine, CLIPMultimodalSearch
from src.rag.vector_store import RetailVectorStore
from src.rag.advanced_rag import AdvancedHybridRAGAssistant
from src.agents.action_agent import RetailActionAgent
from src.agents.multi_agent_graph import MultiAgentRetailWorkflow


class RetailMindPlatformService:
    """Unified Enterprise Platform Service (Day 22 Milestone: Supervisor Multi-Agent Workflow Live)."""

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
        self.multi_agent_workflow = MultiAgentRetailWorkflow()

    def handle_customer_request(self, query: str) -> dict:
        return self.multi_agent_workflow.invoke(query)

    def ask_grounded_assistant(self, question: str, doc_type: str = None) -> dict:
        return self.rag_assistant.ask(question, doc_type=doc_type)

    def ask_support_with_voice(self, question: str) -> dict:
        workflow_res = self.multi_agent_workflow.invoke(question)
        audio_meta = self.voice_engine.speak_reply(workflow_res["response"], tag="multi_agent_voice")
        return {
            **workflow_res,
            "audio_path": audio_meta["audio_path"],
            "tts_engine": audio_meta["engine"]
        }


if __name__ == "__main__":
    service = RetailMindPlatformService()
    print("[ACTIVE SERVICE] RetailMind AI — Day 22 Multi-Agent Milestone Active")
    res = service.handle_customer_request(
        "Check order 536381, verify stock for its items, and confirm warranty coverage for RM-AUD-001."
    )
    print("Agents Executed:", res["agents_executed"])
    print("Citations      :", res["citations"])
    print("Final Response :", res["response"])
