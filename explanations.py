"""Markdown explanations for Streamlit: libraries, LangChain usage, sample code, model-task fit."""

from __future__ import annotations

# Rationale: why this model fits chat / assistant-style tasks (invoke, stream, batch, compare, presets)
CHAT_MODEL_WHY: dict[str, str] = {
    "gpt-4.1-nano": "Smallest GPT-4.1 tier—best for **high-volume, low-latency** replies, quick drafts, and cost-sensitive chat.",
    "gpt-4.1-mini": "Strong **general-purpose** balance of quality, speed, and cost—good default for chains, streaming, and batch prompts.",
    "openai/gpt-oss-20b": "Open-weight–style OSS line—useful for **instruction following** and experimentation when you want a mid-size model.",
    "openai/gpt-oss-120b": "Larger OSS variant—**better reasoning and nuance** on harder prompts, still via the same chat API.",
    "gemini-2.0-flash": "Very **fast** Google model—great for interactive UI, streaming, and short-turn chat.",
    "gemini-2.5-pro": "Heavier **Gemini** tier—prefer for **complex reasoning**, long instructions, or subtle rewriting.",
    "gemini-2.5-flash": "Fast **Gemini 2.5**—good middle ground between 2.0 Flash and Pro for quality vs latency.",
    "llama-4-scout-17b-16e-instruct": "Meta **Llama 4** instruct—solid open-family behavior for chat and structured follow-up.",
    "llama-3.3-70b-versatile": "Large **Llama 3.3**—strong for **versatile** assistant tasks, summaries, and code-ish help.",
    "llama-3.1-8b-instant": "Small and **instant**—great for snappy responses when quality bar is moderate.",
    "llama-guard-4-12b": "**Safety / policy** oriented—use when you need cautious outputs or moderation-style behavior, not general creative chat.",
    "sarvam-m": "Sarvam **regional / multilingual** focus—use when Indic languages or Sarvam-tuned behavior matters.",
    "groq/compound": "Groq **compound** routing—good for agentic/tool-like flows if your gateway exposes compound behavior.",
    "groq/compound-mini": "Lighter **compound** variant—faster, cheaper compound-style runs.",
    "qwen/qwen3-32b": "Qwen **32B**—strong reasoning/code/math in many benchmarks; good for analytical assistant presets.",
    "gpt-4o-mini": "Compact **GPT-4o** family—reliable default for chat and tools when 4.1 IDs are unavailable.",
    "gpt-4o": "Full **GPT-4o**—higher quality multimodal-capable line (when exposed as text here)—use for harder prompts.",
}

EMBEDDING_MODEL_WHY: dict[str, str] = {
    "text-embedding-3-small": "OpenAI **v3 small**—widely used, good **general semantic** search and clustering; moderate dimensions/cost.",
    "gemini-embedding-001": "Google **Gemini** embedding space—pair with Gemini chat models if you want consistent vendor semantics.",
    "togethercomputer/m2-bert-80M-32k-retrieval": "**Retrieval-tuned** BERT-style—intended for **semantic retrieval** and passage matching (long 32k context).",
}

PRESET_TASK_WHY: dict[str, str] = {
    "Translate to French": "Needs **faithful paraphrase** across languages—larger instruction-tuned models (4.1 Mini, Gemini Pro, Llama 70B) usually outperform tiny models.",
    "Summarize (bullet points)": "Rewards **compression and structure**—mini/mid models often enough; use Pro-tier for long or technical source text.",
    "Code review (find issues)": "Benefits from **code-aware** models (GPT-4 class, Qwen, larger Llama); smaller models may miss subtle bugs.",
    "Explain like I'm five": "Simple wording—**small/fast** models often succeed; larger models add nuance if the source is technical.",
}

# System prompts for direct-API samples (match Assistants tab)
PRESET_SDK_SYSTEM: dict[str, str] = {
    "Translate to French": "You translate the user's text to French. Reply with only the translation.",
    "Summarize (bullet points)": "Summarize the user's text in concise bullet points.",
    "Code review (find issues)": "Review the code for bugs, style, and security. Use short bullet points.",
    "Explain like I'm five": "Explain the user's text in very simple language a child could understand.",
}

IMAGE_MODEL_WHY = (
    "**Gemini image preview**—suited for **text-to-image** via your gateway’s images API; "
    "quality/cost tradeoffs depend on EURI’s routing, not LangChain."
)

IMAGE_MODEL = "gemini-3-pro-image-preview"

# Shown in every “direct API” snippet so users can copy-paste against EURI.
EURI_OPENAI_CLIENT = '''from openai import OpenAI

client = OpenAI(
    api_key="YOUR_EURI_API_KEY",
    base_url="https://api.euron.one/api/v1/euri",
)
'''


def _sdk_chat_completion(model_id: str, stream: bool = False) -> str:
    """Minimal chat.completions snippet for the given model."""
    if not stream:
        return f"""{EURI_OPENAI_CLIENT}
response = client.chat.completions.create(
    model="{model_id}",
    messages=[
        {{"role": "system", "content": "You are a concise, helpful assistant."}},
        {{"role": "user", "content": "What is LangChain in one sentence?"}},
    ],
)
print(response.choices[0].message.content)
"""
    return f"""{EURI_OPENAI_CLIENT}
stream = client.chat.completions.create(
    model="{model_id}",
    messages=[
        {{"role": "user", "content": "Say hello in five words."}},
    ],
    stream=True,
)
for chunk in stream:
    if chunk.choices and chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="")
"""


def _sdk_embeddings(model_id: str) -> str:
    return f"""{EURI_OPENAI_CLIENT}
response = client.embeddings.create(
    model="{model_id}",
    input="The quick brown fox jumps over the lazy dog.",
)

print(len(response.data[0].embedding))  # vector dimension
print(response.data[0].embedding[:5])   # first 5 dimensions
"""


def _sdk_images() -> str:
    return f"""{EURI_OPENAI_CLIENT}
response = client.images.generate(
    model="{IMAGE_MODEL}",
    prompt="A minimal vector illustration of a robot reading a book.",
    n=1,
)
# Use b64_json or url depending on response:
# print(response.data[0].b64_json[:80], "...")
"""


def _chat_why(model_id: str) -> str:
    return CHAT_MODEL_WHY.get(
        model_id,
        "General **chat completion** model—pick smaller IDs for speed/cost, larger for harder reasoning.",
    )


def _embed_why(model_id: str) -> str:
    return EMBEDDING_MODEL_WHY.get(
        model_id,
        "Embedding model—use provider-specific small models for speed, larger/dedicated retrieval models for search quality.",
    )


def explain_chat_subtask(
    subtask: str,
    model_label: str,
    model_id: str,
) -> str:
    """invoke | stream | batch — same chain, different Runnable execution."""
    why = _chat_why(model_id)
    sub = {
        "invoke": (
            "**Invoke** runs `chain.invoke({...})` once and returns the **full** completion. "
            "Use for one-off Q&A and deterministic runs."
        ),
        "stream": (
            "**Stream** uses `chain.stream({...})` and yields **chunks** (tokens) as they arrive—"
            "best for responsive UI and long answers."
        ),
        "batch": (
            "**Batch** uses `chain.batch([{...}, ...])` to send **many prompts** in one logical batch "
            "(provider may parallelize). Good for lists of independent tasks."
        ),
    }.get(subtask, "")
    if subtask == "invoke":
        sdk = _sdk_chat_completion(model_id, stream=False)
    elif subtask == "stream":
        sdk = _sdk_chat_completion(model_id, stream=True)
    else:
        sdk = f"""{EURI_OPENAI_CLIENT}
prompts = ["Summarize LangChain in one sentence.", "Summarize LangGraph in one sentence."]
for user_prompt in prompts:
    r = client.chat.completions.create(
        model="{model_id}",
        messages=[{{"role": "user", "content": user_prompt}}],
    )
    print(r.choices[0].message.content)
"""
    return f"""#### Chat & chain — **{subtask}** (with selected model)
**Model:** `{model_label}` → `{model_id}`

**Libraries:** `langchain-core` (LCEL), `langchain-openai` (`ChatOpenAI`), `streamlit`, `python-dotenv`.

**Is LangChain used?** **Yes** — same `prompt | llm | StrOutputParser()` chain; only the **execution method** changes.

**What this subtask does**  
{sub}

**LangChain sample**
```python
# invoke
out = chain.invoke({{"topic": "..."}})

# stream
for chunk in chain.stream({{"topic": "..."}}):
    ...

# batch
outs = chain.batch([{{"topic": "a"}}, {{"topic": "b"}}])
```

**Direct OpenAI SDK (EURI)** — same idea without LangChain:
```python
{sdk.strip()}
```

**Why this model**  
{why}
"""


def explain_chat_and_chain(model_label: str, model_id: str) -> str:
    why = _chat_why(model_id)
    sdk = _sdk_chat_completion(model_id, stream=False)
    return f"""#### Task: Chat & chain (invoke · stream · batch)
**Selected model:** `{model_label}` → `{model_id}`

**Libraries used**
- `streamlit` — UI
- `python-dotenv` — load `.env`
- `langchain-core` — `ChatPromptTemplate`, `StrOutputParser`, LCEL composition
- `langchain-openai` — `ChatOpenAI` (OpenAI-compatible HTTP to EURI)
- `openai` (transitive) — HTTP client used under the hood

**Is LangChain used?** **Yes.** Prompting and output parsing are LangChain; the LLM is wrapped in `ChatOpenAI`.

**LangChain sample (this tab)**
```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a concise, helpful assistant."),
    ("human", "{{topic}}"),
])
chain = prompt | llm | StrOutputParser()
chain.invoke({{"topic": "..."}})       # sync
chain.stream({{"topic": "..."}})       # tokens
chain.batch([{{"topic": "a"}}, ...])   # many prompts
```

**Direct OpenAI SDK (EURI)** — minimal chat completion:
```python
{sdk.strip()}
```

**Why this model for this task**  
{why}
"""


def explain_compare_model_side(side: str, model_label: str, model_id: str) -> str:
    """Single model + 'compare two outputs' task (libraries same as full compare)."""
    why = _chat_why(model_id)
    sdk = _sdk_chat_completion(model_id, stream=False)
    return f"""#### Task: Compare models — **Model {side}**
**Selected:** `{model_label}` → `{model_id}`

Same stack as the full comparison tab: **LangChain** `ChatPromptTemplate` + two `ChatOpenAI` instances; this button only documents **this** model’s role.

**Libraries:** `langchain-core`, `langchain-openai`, `streamlit`, `python-dotenv`.

**Is LangChain used?** **Yes** (for the paired run in this tab).

**Direct OpenAI SDK (EURI)** — call this model alone:
```python
{sdk.strip()}
```

**Why this model for side-by-side comparison**  
{why}
"""


def explain_compare(model_a_label: str, model_a_id: str, model_b_label: str, model_b_id: str) -> str:
    wa = _chat_why(model_a_id)
    wb = _chat_why(model_b_id)
    shared_prompt = "Explain RAG in two sentences."
    sdk = f"""{EURI_OPENAI_CLIENT}
user_prompt = "{shared_prompt}"

out_a = client.chat.completions.create(
    model="{model_a_id}",
    messages=[
        {{"role": "system", "content": "You are a helpful assistant."}},
        {{"role": "user", "content": user_prompt}},
    ],
)
out_b = client.chat.completions.create(
    model="{model_b_id}",
    messages=[
        {{"role": "system", "content": "You are a helpful assistant."}},
        {{"role": "user", "content": user_prompt}},
    ],
)
print("A:", out_a.choices[0].message.content)
print("B:", out_b.choices[0].message.content)
"""
    return f"""#### Task: Compare two models on the same prompt
**Model A:** `{model_a_label}` → `{model_a_id}`  
**Model B:** `{model_b_label}` → `{model_b_id}`

**Libraries used** — same as Chat & chain (`langchain-core`, `langchain-openai`, `streamlit`, `dotenv`).

**Is LangChain used?** **Yes.** Two separate `ChatOpenAI` instances and two LCEL chains share one `ChatPromptTemplate`.

**LangChain sample**
```python
p = ChatPromptTemplate.from_messages(
    [("system", "You are a helpful assistant."), ("human", "{{q}}")]
)
out_a = (p | llm_a | StrOutputParser()).invoke({{"q": prompt_text}})
out_b = (p | llm_b | StrOutputParser()).invoke({{"q": prompt_text}})
```

**Direct OpenAI SDK (EURI)** — same user message, two `model` values:
```python
{sdk.strip()}
```

**Why these models**  
- **A:** {wa}  
- **B:** {wb}  

Use **different families** (e.g. GPT vs Gemini vs Llama) to see style and factual differences; use **similar sizes** for a fairer speed comparison.
"""


def explain_embeddings(emb_label: str, model_id: str) -> str:
    why = _embed_why(model_id)
    sdk = _sdk_embeddings(model_id)
    return f"""#### Task: Text → embedding vector
**Selected model:** `{emb_label}` → `{model_id}`

**Libraries used**
- `langchain-openai` — `OpenAIEmbeddings` (OpenAI-compatible `/embeddings` via EURI)
- `langchain-core` — `Embeddings` interface
- `streamlit`, `python-dotenv`

**Is LangChain used?** **Yes.** `OpenAIEmbeddings.embed_query(text)` wraps the embeddings API.

**LangChain sample**
```python
from langchain_openai import OpenAIEmbeddings

emb = OpenAIEmbeddings(model="{model_id}", api_key=key, base_url=euri_base_url)
vec = emb.embed_query("Your text here")  # list[float]
```

**Direct OpenAI SDK (EURI)** — same endpoint the wrapper calls:
```python
{sdk.strip()}
```

**Why this model for this task**  
{why}
"""


def explain_similarity(emb_label: str, model_id: str) -> str:
    emb_block = explain_embeddings(emb_label, model_id)
    sdk_two = f"""{EURI_OPENAI_CLIENT}
text_a = "The cat sits on the mat."
text_b = "A kitten rests on the rug."

e1 = client.embeddings.create(model="{model_id}", input=text_a)
e2 = client.embeddings.create(model="{model_id}", input=text_b)
v1, v2 = e1.data[0].embedding, e2.data[0].embedding

def cosine_similarity(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    return dot / (na * nb) if na and nb else 0.0

print(cosine_similarity(v1, v2))
"""
    return f"""{emb_block}

---

#### Extra: similarity step (two embeddings + cosine)
Cosine similarity is computed in **plain Python** on the two vectors (you can also use **NumPy** in your own projects).

**Direct OpenAI SDK (EURI)** — embed two strings, then cosine:
```python
import math

{sdk_two.strip()}
```

**Why this embedding model** matters for similarity: same as the Embeddings tab—choose **retrieval** models if you match documents, **general** embeddings for paraphrase similarity.
"""


def explain_preset(preset_name: str, model_label: str, model_id: str) -> str:
    task_why = PRESET_TASK_WHY.get(preset_name, "Task-specific assistant behavior via system prompt.")
    model_why = _chat_why(model_id)
    system_prompt = PRESET_SDK_SYSTEM.get(preset_name, "You are a helpful assistant.")
    sdk = f"""{EURI_OPENAI_CLIENT}
system_prompt = {system_prompt!r}
response = client.chat.completions.create(
    model="{model_id}",
    messages=[
        {{"role": "system", "content": system_prompt}},
        {{"role": "user", "content": "Your input text or code here."}},
    ],
)
print(response.choices[0].message.content)
"""
    return f"""#### Task: Preset assistant — **{preset_name}**
**Selected model:** `{model_label}` → `{model_id}`

**Libraries used** — `langchain-core` (prompt + LCEL), `langchain-openai` (`ChatOpenAI`), `streamlit`, `dotenv`.

**Is LangChain used?** **Yes.** System prompt + user message are a `ChatPromptTemplate`; output via `StrOutputParser`.

**LangChain sample**
```python
pt = ChatPromptTemplate.from_messages(
    [("system", "<task-specific system prompt>"), ("human", "{{text}}")]
)
out = (pt | llm | StrOutputParser()).invoke({{"text": user_text}})
```

**Direct OpenAI SDK (EURI)** — `system` + `user` roles:
```python
{sdk.strip()}
```

**Why this preset**  
{task_why}

**Why this model**  
{model_why}
"""


def explain_image() -> str:
    sdk = _sdk_images()
    return f"""#### Task: Image generation
**Model:** `{IMAGE_MODEL}` (from your EURI image catalog)

**Libraries used**
- `openai` — official `OpenAI` client: `client.images.generate(...)` (OpenAI-compatible **Images** API)
- `streamlit` — display `b64_json` or URL
- `python-dotenv` — secrets

**Is LangChain used?** **No** for this tab. LangChain is not required for the Images API; the app uses the **OpenAI SDK** directly so the request matches common gateways.

**Direct OpenAI SDK (EURI)**
```python
{sdk.strip()}
```

**Why this model for this task**  
{IMAGE_MODEL_WHY}
"""


def _sdk_speech_to_text(stt_model: str, language: str = "en") -> str:
    lang = language.strip()
    lang_kw = f'\n        language="{lang}",' if lang else ""
    return f"""{EURI_OPENAI_CLIENT}
with open("recording.mp3", "rb") as audio_file:
    response = client.audio.transcriptions.create(
        model="{stt_model}",
        file=audio_file,{lang_kw}
    )

print(response.text)
"""


def explain_speech_stt(stt_model: str, language: str = "en") -> str:
    sdk = _sdk_speech_to_text(stt_model, language)
    return f"""#### Speech-to-text (STT)
**Model:** `{stt_model}` · **Language (optional):** `{language or "(auto)"}`

**Libraries:** `openai` (Audio API), `streamlit` (upload / mic).  
**Is LangChain used?** **No** — STT is a direct `openai` call; LangChain does not need to sit in the path for a simple transcription.

**Direct OpenAI SDK (EURI)** — `audio.transcriptions.create`:
```python
{sdk.strip()}
```

**Typical formats:** `mp3`, `wav`, `m4a`, `webm`. Max size depends on EURI limits.
"""
