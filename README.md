# WB-AI / ExampleAI

ExampleAI is implemented in C++ and exposed directly as a Python extension
module. There is no Python implementation layer: `exampleai` is the compiled
C++ library with a Python-compatible API.

```python
import exampleai

ai = exampleai.ai
ai.remember("Call me Avyu")
print(ai.train(preset="thorough", queries=["capital of France"]))
print(ai.ask("What is the capital of France?"))
ai.start()
```

Import creates `memory.json` and `traineddata.json` in the current directory.
Set `WB_AI_DATA_DIR` before starting Python to choose another data directory.
The memory file keeps user preferences; traineddata stores indexed source
snippets across restarts. Training presets (`easy`, `balanced`, `thorough`,
`veryhard`, `ultrahard`) control web search volume. They do not fine-tune model
weights. `urls=[...]` records known source URLs; `queries=[...]` searches the
web and indexes result snippets. A small English vocabulary seed is included.

Optional OpenAI-compatible answer synthesis:

```bash
export WB_AI_API_KEY="your-key"
export WB_AI_API_URL="https://provider.example/v1/chat/completions"
export WB_AI_MODEL="provider-model"
```

A configured provider receives the question and retrieved snippets. No API key
is bundled or promised to be free. Set `use_ai=False` to prevent remote AI use.
Web search requires network access and can be affected by provider/site changes.

## Build and install

Requires Python 3.9+, CMake, a C++17 compiler, and scikit-build-core:

```bash
python -m pip install .
```
