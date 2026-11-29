from src.assistant.llm_assistant import ReviewThemeSummarizer
from src.creative.marketing_generator import MarketingImageGenerator
from src.creative.variation_video_studio import VariationAndVideoStudio
from src.multimodal.voice_and_clip import TTSVoiceEngine, CLIPMultimodalSearch
from src.rag.vector_store import RetailVectorStore
from src.rag.rag_assistant import RetailRAGAssistant


class RetailMindPlatformService:
    """Unified Enterprise Platform Service (Day 19: Grounded RAG Assistant Replaces Ungrounded Chatbot)."""

    def __init__(self):
        self.summarizer = ReviewThemeSummarizer()
        self.creative_studio = MarketingImageGenerator()
        self.variation_studio = VariationAndVideoStudio()
        self.voice_engine = TTSVoiceEngine()
        self.multimodal_search = CLIPMultimodalSearch()
        self.vector_store = RetailVectorStore()
        if not self.vector_store.load():
            self.vector_store.build_and_persist()
        self.rag_assistant = RetailRAGAssistant()

    def ask_grounded_assistant(self, question: str, doc_type: str = None) -> dict:
        return self.rag_assistant.ask(question, doc_type=doc_type)

    def ask_support_with_voice(self, question: str) -> dict:
        rag_result = self.rag_assistant.ask(question)
        audio_meta = self.voice_engine.speak_reply(rag_result["answer"], tag="rag_voice")
        return {
            **rag_result,
            "audio_path": audio_meta["audio_path"],
            "tts_engine": audio_meta["engine"]
        }

    def search_catalog_text(self, query: str, top_k: int = 2) -> list[dict]:
        return self.multimodal_search.search_by_text(query, top_k=top_k)


if __name__ == "__main__":
    service = RetailMindPlatformService()
    print("[ACTIVE SERVICE] RetailMind AI ? Day 19 Grounded RAG Q&A Live\n")

    resp = service.ask_grounded_assistant("What happens if a package has no carrier scan for over 7 business days?")
    print("Question :", resp["question"])
    print("Citations:", resp["citations"])
    print("Answer   :", resp["answer"])
    print("Passages :", len(resp["supporting_passages"]), "verified chunks returned for staff inspection.")
