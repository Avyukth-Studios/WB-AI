# ExampleAI — C++ core with Python FFI

`exampleai` is a compiled C++ library exposed directly to Python. It persists
memory and summarized training data locally, searches public websites,
extracts readable text, and optionally uses an OpenAI-compatible API fallback.

```python
import exampleai

exampleai.remember("From now on, call me Avyu")
exampleai.train("ultrahard", queries=["French capital"], include_dictionary=True)
print(exampleai.ask("What is the capital of France?"))
exampleai.start()
```

A second positional preset may be written naturally:

```python
exampleai.ai.train("veryhard", "ultrahard")
```

The extra preset is ignored with a warning and the first preset controls work.
Recommended explicit usage is `exampleai.train(preset="ultrahard", ...)`.

## Persistent files

The library creates these files beside `WB_AI_DATA_DIR`, or beside the current
working directory:

- `memory.json` — facts and preferences supplied with `remember()`.
- `traineddata.json` — deduplicated, extractive summaries of every indexed source.

Both files are created on import and updated atomically. `train()` does not
start from scratch; existing documents are retained and merged.

## Training presets

| Preset | Search queries/results | Index depth |
|---|---:|---:|
| easy | 2 / 2 | 2 |
| balanced | 3 / 4 | 4 |
| thorough | 6 / 6 | 6 |
| veryhard | 8 / 8 | 8 |
| ultrahard | 12 / 10 | 10 |

Presets control retrieval volume, not neural-network epoch counts. The C++ core
indexes public web pages and, optionally, a basic English vocabulary seed.
Explicit `urls=[...]` are fetched and indexed directly.

## Optional AI fallback

```bash
export WB_AI_API_KEY="provider-key"
export WB_AI_API_URL="https://provider.example/v1/chat/completions"
export WB_AI_MODEL="provider-model"
```

Without a key, ExampleAI answers from persistent evidence and returns source
URLs. With a key, it only sends the question, remembered facts, and retrieved
snippets to the configured provider. No provider or free key is bundled.

## Build

```bash
python -m pip install .
```

Requires Python 3.9+, CMake, and C++17.
