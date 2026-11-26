"""
MiniGPT — a free, local ChatGPT-style app.
Flow: user prompt -> local LLM (Ollama) -> chat memory -> streamed reply

Run:  streamlit run app.py      (needs Ollama running with at least one model)
Cloud demo: set GEMINI_API_KEY or GROQ_API_KEY (environment variable or Streamlit secret) to use a cloud API.
"""
import contextlib
import os
import tempfile
import uuid
from pathlib import Path

import ollama
import streamlit as st

# On Streamlit Community Cloud the API key is stored as a secret: make it visible to minigpt.cloud.
try:
    for _key in ("GEMINI_API_KEY", "GROQ_API_KEY"):
        if _key in st.secrets:
            os.environ.setdefault(_key, st.secrets[_key])
except Exception:  # no secrets file: local Ollama mode
    pass

from minigpt import cloud, tools  # noqa: E402  (must come after the secret is loaded)
from minigpt.documents import SUPPORTED_TYPES, as_sources, load_pages, make_chunks, search, with_context
from minigpt.formatting import format_source, format_tool_call, make_title, slugify, to_markdown
from minigpt.llm import ReplyStats, always_thinks, build_messages, list_models, stream_chat, supports_tools
from minigpt.storage import ChatStore

PREFERRED_MODELS = ["qwen3:1.7b", "gemma3:1b"]
CHAT_MODE, ARENA_MODE = "💬 Chat", "⚔️ Model arena"

PERSONAS = {
    "Helpful assistant": "You are MiniGPT, a friendly and helpful assistant. Answer clearly and concisely.",
    "Coding tutor": "You are MiniGPT, a patient coding tutor. Explain step by step with short code examples, "
                    "and check the learner's understanding.",
    "Interview coach": "You are MiniGPT, a technical interview coach. Ask one question at a time, "
                       "wait for the answer, then give honest feedback.",
    "Explain like I'm 5": "You are MiniGPT. Explain everything in very simple words, using everyday analogies.",
}

STARTERS = [
    "Explain recursion with a simple example",
    "Quiz me on Python basics",
    "What is 17% of 2,499, and what's 2 ** 3 - 4?",
    "What day is it today, and how many feet is 5 km?",
]
FILE_STARTERS = [
    "Summarize this file in 5 bullet points",
    "What are the most important facts in it?",
    "What questions does this file answer?",
    "Explain the hardest part simply",
]

wide = st.session_state.get("mode") == ARENA_MODE
st.set_page_config(page_title="MiniGPT", page_icon="🤖", layout="wide" if wide else "centered")


@st.cache_resource
def shared_store() -> ChatStore:
    return ChatStore()


def get_store() -> ChatStore:
    """Locally, one saved history. In the public cloud demo, every visitor gets their own private
    database for their browser session, so nobody sees anyone else's chats or files."""
    if not cloud.enabled():
        return shared_store()
    if "store" not in st.session_state:
        path = Path(tempfile.gettempdir()) / f"minigpt-{uuid.uuid4().hex}.db"
        st.session_state.store = ChatStore(path)
    return st.session_state.store


@st.cache_data(ttl=30)
def cached_models():
    try:
        return list_models()
    except Exception:
        return None


def default_index(models, avoid=None):
    """Index of the first preferred model that is installed (optionally skipping one)."""
    for name in PREFERRED_MODELS + models:
        if name in models and name != avoid:
            return models.index(name)
    return 0


def prompt_settings():
    """Personality, system prompt, creativity and tools controls (shared by both modes)."""
    persona = st.selectbox("Personality", list(PERSONAS))
    system_prompt = st.text_area("System prompt", PERSONAS[persona], height=110)
    temperature = st.slider("Creativity (temperature)", 0.0, 1.5, 0.7, 0.1,
                            help="Low = focused and predictable. High = more creative and varied.")
    use_tools = st.toggle("🛠️ Tools: calculator, date & time, units", value=True,
                          help="Lets the model call real Python functions for exact answers. "
                               "Only works with models that support tools (like qwen3).")
    return system_prompt, temperature, use_tools


def show_tools(tools):
    for tool in tools or []:
        st.caption(f"🛠️ Used `{format_tool_call(tool)}`")


def show_sources(sources):
    if not sources:
        return
    with st.expander(f"📎 Sources ({len(sources)})"):
        for i, src in enumerate(sources, start=1):
            st.markdown(f"**{format_source(i, src)}**")
            st.caption(src["text"])


def add_files(store: ChatStore, chat_id: int, files) -> list[str]:
    """Read, chunk and save uploaded files. Returns error messages for files that couldn't be read."""
    errors = []
    for f in files:
        try:
            pages = load_pages(f.name, f.getvalue())
            store.add_document(chat_id, f.name, len(pages), make_chunks(pages))
        except Exception as e:  # unreadable PDF, scanned PDF with no text, etc.
            errors.append(f"Couldn't read **{f.name}**: {e}")
    return errors


def render_reply(model, messages, temperature, use_tools, sources=None):
    """Stream one reply into the current container. Returns (text, stats), or (None, None) on error."""
    stats = ReplyStats(sources=sources or [])
    try:
        # 'Thinking' models reason silently before answering, which can take a minute: show a timer.
        waiting = (st.spinner(f"💭 {model} is thinking…", show_time=True) if always_thinks(model)
                   else contextlib.nullcontext())
        with waiting:
            text = st.write_stream(stream_chat(model, messages, temperature, stats, use_tools=use_tools))
    except ollama.ResponseError as e:
        st.error(f"Ollama error: {e.error}")
        return None, None
    except ConnectionError:
        st.error("Lost connection to Ollama. Make sure the Ollama app is running.")
        return None, None
    except Exception as e:
        if not cloud.enabled():
            raise
        # e.g. the free plan's rate limit was reached, or the model is temporarily unavailable
        st.error(f"The cloud AI service returned an error. Please wait a moment and try again, or pick another model in ⚙️ Settings. ({cloud.error_message(e)})")
        return None, None
    show_tools(stats.tools)
    show_sources(stats.sources)
    st.caption(f"{model} · {stats.label()}")
    return text, stats


def stats_caption(model, stats):
    if stats:
        show_tools(stats.get("tools"))
        show_sources(stats.get("sources"))
        st.caption(f"{model} · {ReplyStats(**stats).label()}")


# ====================================================================== Chat mode
def chat_page(store: ChatStore, models: list[str]):
    with st.sidebar:
        if st.button("➕ New chat", width="stretch"):
            st.session_state.chat_id = None
            st.rerun()

        with st.expander("⚙️ Settings"):
            model = st.selectbox("Model", models, index=default_index(models),
                                 help="Small models (1–2B) are fast. Bigger ones (8B) and 'thinking' ones (qwen3:4b) answer better but are "
                                      "much slower if they don't fit in your graphics card's memory. "
                                      "Compare them in ⚔️ Model arena.")
            system_prompt, temperature, use_tools = prompt_settings()
            if use_tools and not supports_tools(model):
                st.caption(f"ℹ️ {model} can't use tools, so they're off for this model.")
            memory_turns = st.slider("Memory (past messages sent)", 2, 40, 20, step=2,
                                     help="How much of the conversation the model can 'remember'.")

        st.subheader("History")
        chats = store.list_chats()
        if not chats:
            st.caption("Your saved chats will appear here.")
        for chat in chats[:30]:
            current = chat["id"] == st.session_state.get("chat_id")
            if st.button(chat["title"], key=f"chat_{chat['id']}", width="stretch",
                         type="primary" if current else "secondary"):
                st.session_state.chat_id = chat["id"]
                st.rerun()

    chat_id = st.session_state.get("chat_id")
    chat = store.get_chat(chat_id) if chat_id else None
    if chat_id and not chat:  # the chat was deleted
        st.session_state.chat_id = chat_id = None
    messages = store.get_messages(chat_id) if chat_id else []

    # ---- header actions: export / delete ----
    if chat:
        left, mid, right = st.columns([6, 2, 2], vertical_alignment="center")
        left.markdown(f"**{chat['title']}**")
        mid.download_button("⬇️ Export", data=to_markdown(chat["title"], messages),
                            file_name=f"{slugify(chat['title'])}.md", mime="text/markdown", width="stretch")
        with right.popover("🗑️ Delete", width="stretch"):
            st.write("Delete this chat permanently?")
            if st.button("Yes, delete", type="primary"):
                store.delete_chat(chat_id)
                st.session_state.chat_id = None
                st.rerun()

    # ---- files attached to this chat ----
    for error in st.session_state.pop("file_errors", []):
        st.error(error)
    documents = store.list_documents(chat_id) if chat_id else []
    for doc in documents:
        info, remove = st.columns([12, 1], vertical_alignment="center")
        pages = f"{doc['pages']} pages · " if doc["name"].lower().endswith(".pdf") else ""
        info.caption(f"📄 **{doc['name']}** · {pages}{doc['chunks']} chunks")
        if remove.button("✕", key=f"doc_{doc['id']}", help=f"Remove {doc['name']} from this chat"):
            store.delete_document(doc["id"])
            st.rerun()

    # ---- conversation ----
    for m in messages:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m["role"] == "assistant":
                stats_caption(m["model"], m["stats"])

    if not messages:
        st.markdown("#### Ask about your file" if documents else "#### What can I help with?")
        if not documents:
            st.caption("📎 Tip: attach a PDF or text file with the paperclip in the message box to chat with it.")
        cols = st.columns(2)
        for i, starter in enumerate(FILE_STARTERS if documents else STARTERS):
            if cols[i % 2].button(starter, key=f"starter_{i}", width="stretch"):
                st.session_state.starter = starter
                st.rerun()
    else:
        last = messages[-1]
        label = "🔄 Regenerate" if last["role"] == "assistant" else "🔁 Retry"
        if st.button(label, help="Ask the model to answer the last message again"):
            if last["role"] == "assistant":
                store.delete_message(last["id"])
            st.session_state.regenerate = True
            st.rerun()

    # ---- new prompt (typed, starter button, or regenerate) ----
    starter = st.session_state.pop("starter", None)
    regenerate = st.session_state.pop("regenerate", False)
    submitted = st.chat_input("Ask MiniGPT anything, or attach a file...",
                              accept_file="multiple", file_type=SUPPORTED_TYPES)
    prompt = (submitted.text.strip() if submitted else "") or starter
    files = submitted.files if submitted else []
    if not prompt and not regenerate and not files:
        return

    if chat_id is None:
        chat_id = store.create_chat(make_title(prompt or files[0].name))
        st.session_state.chat_id = chat_id
    if files:
        st.session_state.file_errors = add_files(store, chat_id, files)
        if not prompt:  # just attached files: show them and the file starters
            st.rerun()
    if prompt:
        store.add_message(chat_id, "user", prompt)
        with st.chat_message("user"):
            st.markdown(prompt)

    history = store.get_messages(chat_id)
    # Retrieval (RAG): find the file excerpts that best match the question and add them to the prompt.
    hits = search(store.get_chunks(chat_id), history[-1]["content"]) if history else []
    prompt_messages = with_context(build_messages(system_prompt, history, memory_turns), hits)
    with st.chat_message("assistant"):
        text, stats = render_reply(model, prompt_messages, temperature, use_tools, sources=as_sources(hits))
    if text is not None:
        store.add_message(chat_id, "assistant", text, model=model, stats=stats.as_dict())
        st.rerun()


# ====================================================================== Model arena
def arena_page(models: list[str]):
    with st.sidebar:
        st.subheader("Contenders")
        model_a = st.selectbox("Model A", models, index=default_index(models))
        model_b = st.selectbox("Model B", models, index=default_index(models, avoid=model_a))
        system_prompt, temperature, use_tools = prompt_settings()
        if st.button("🗑️ Clear arena", width="stretch"):
            st.session_state.rounds = []
            st.rerun()

    st.markdown("Ask one question and watch two local models answer it **side by side**, "
                "with speed stats for each.")
    if len(models) < 2:
        st.info("Download a second model to compare, for example: `ollama pull gemma3:1b`")

    rounds = st.session_state.setdefault("rounds", [])
    for rnd in rounds:
        with st.chat_message("user"):
            st.markdown(rnd["prompt"])
        cols = st.columns(2)
        for col, answer in zip(cols, rnd["answers"]):
            with col.container(border=True):
                st.markdown(f"**{answer['model']}**")
                st.markdown(answer["text"])
                stats_caption(answer["model"], answer["stats"])
        a, b = (ReplyStats(**x["stats"]) for x in rnd["answers"])
        if a.tokens_per_sec and b.tokens_per_sec and rnd["answers"][0]["model"] != rnd["answers"][1]["model"]:
            fast, slow = (0, 1) if a.tokens_per_sec >= b.tokens_per_sec else (1, 0)
            speeds = (a.tokens_per_sec, b.tokens_per_sec)
            st.caption(f"⚡ {rnd['answers'][fast]['model']} was "
                       f"{speeds[fast] / speeds[slow]:.1f}× faster")

    prompt = st.chat_input("Ask both models...")
    if not prompt:
        return
    with st.chat_message("user"):
        st.markdown(prompt)
    messages = build_messages(system_prompt, [{"role": "user", "content": prompt}], 1)
    answers = []
    for col, model in zip(st.columns(2), (model_a, model_b)):
        with col.container(border=True):
            st.markdown(f"**{model}**")
            text, stats = render_reply(model, messages, temperature, use_tools)
        if text is None:
            return
        answers.append({"model": model, "text": text, "stats": stats.as_dict()})
    rounds.append({"prompt": prompt, "answers": answers})
    st.rerun()


# ====================================================================== Main
st.title("🤖 MiniGPT")
if cloud.enabled():
    st.caption("Your own ChatGPT: chat with your files, tools and a model arena.")
    st.info(f"🌐 **Live demo**, running on {cloud.provider().name}'s free cloud API. On your own computer, MiniGPT runs fully "
            "offline with Ollama. Your chats and files here are private to this browser tab and are "
            "deleted when you close it.", icon="ℹ️")
else:
    st.caption("Your own ChatGPT: chat with your files, tools, saved chats and a model arena. "
               "Free and local, powered by Ollama.")

# The date/time tool should use the visitor's time zone, not the server's (UTC in the cloud).
tools.user_timezone.set(st.context.timezone)

models = cached_models()
if models is None:
    if cloud.enabled():
        st.error(f"Can't reach the cloud AI service. Check that the {cloud.provider().env_var} secret is correct.")
    else:
        st.error("Can't reach Ollama. Start the Ollama app (or run `ollama serve`) and refresh this page.")
    st.stop()
if not models:
    st.error("Ollama has no models yet. In a terminal, run:  `ollama pull qwen3:1.7b`  then refresh.")
    st.stop()

with st.sidebar:
    mode = st.segmented_control("Mode", [CHAT_MODE, ARENA_MODE], default=CHAT_MODE, key="mode",
                                label_visibility="collapsed")

if mode == ARENA_MODE:
    arena_page(models)
else:
    chat_page(get_store(), models)
