# WB-AI

WB-AI is a Python-callable local C++ language-model library, with an optional
web research helper. Web research is explicit: it searches DuckDuckGo, extracts
text from a limited number of public result pages, and returns source URLs. If
you configure an OpenAI-compatible API key, it can synthesize the evidence or
answer when web results are empty. It does not silently send prompts anywhere;
when configured, the query and retrieved page text are sent to the provider.

## Install

Build/install the package using the normal CMake-backed Python build (CMake and
a C++17 compiler are required):

```bash
python -m pip install .
```

## Research usage

```python
from wb_ai import ResearchAssistant

researcher = ResearchAssistant()
result = researcher.ask("What is the capital of France?")
print(result["answer"])
for source in result["sources"]:
    print(source["title"], source["url"])
```

Without an AI API key, WB-AI returns extracted web evidence and source URLs. To
enable AI synthesis or fallback, configure a provider that offers an
OpenAI-compatible Chat Completions API. Any free tier, model access, and rate
limits depend on that provider; WB-AI does not bundle or promise a free key.

```bash
export WB_AI_API_KEY="your-provider-key"
export WB_AI_API_URL="https://your-provider.example/v1/chat/completions"
export WB_AI_MODEL="your-provider-model"
```

Or pass `api_key`, `api_url`, and `model` to `ResearchAssistant`. A key is
required before any remote AI call. `result["used_ai"]` tells you if one was
used. Be aware that the configured provider receives the question and retrieved
page text. Never commit API keys to the repository.

The existing local `ChatBot` can use the same flow when given a researcher:

```python
from wb_ai import ChatBot, ResearchAssistant

bot = ChatBot("models/model.gguf", researcher=ResearchAssistant())
result = bot.ask_research("What is the capital of France?")
print(result["answer"])
print(result["sources"])
```

The researcher only fetches standard-port public HTTP/HTTPS pages, rejects
non-public network addresses, limits response sizes and page count, and does
not execute page scripts. Search engines and websites may block requests or
change their markup, so results can be incomplete. Follow site terms and
applicable privacy requirements.
