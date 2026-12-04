from .research import ResearchAssistant, SearchResult


class ChatBot:
    """Small API wrapper for an opt-in ResearchAssistant."""

    def __init__(self, model_path=None, context_size=4096, researcher=None):
        if model_path:
            raise RuntimeError("Native GGUF loading is unavailable in this package build.")
        self._messages = []
        self._researcher = researcher

    def ask(self, text, max_tokens=256, temperature=0.7):
        if self._researcher is None:
            raise RuntimeError("Construct ChatBot with researcher=ResearchAssistant().")
        return self._researcher.ask(text)["answer"]

    def ask_research(self, text):
        if self._researcher is None:
            raise RuntimeError("Construct ChatBot with researcher=ResearchAssistant().")
        return self._researcher.ask(text)

    def clear(self):
        self._messages.clear()

    @property
    def messages(self):
        return list(self._messages)
