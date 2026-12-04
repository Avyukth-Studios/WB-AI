from ._wb_ai import Model
from .research import ResearchAssistant, SearchResult


class ChatBot:
    """Small conversation helper around the native local model."""

    def __init__(self, model_path, context_size=4096, researcher=None):
        self._model = Model(model_path, context_size)
        self._messages = []
        self._researcher = researcher

    def ask(self, text, max_tokens=256, temperature=0.7):
        self._messages.append(("user", text))
        answer = self._model.chat(
            self._messages,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        self._messages.append(("assistant", answer))
        return answer

    def ask_research(self, text):
        """Search the web and optionally synthesize an answer with a configured API.

        Pass ``researcher=ResearchAssistant()`` to the constructor. The returned
        dictionary includes source URLs and whether a remote AI provider was used.
        """
        if self._researcher is None:
            raise RuntimeError(
                "Web research is not enabled. Construct ChatBot with "
                "researcher=ResearchAssistant() and configure any API key explicitly."
            )
        return self._researcher.ask(text)

    def clear(self):
        self._messages.clear()

    @property
    def messages(self):
        return list(self._messages)
