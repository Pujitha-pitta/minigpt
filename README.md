# 🤖 MiniGPT

**Your own ChatGPT that runs 100% on your computer.** Chat with your PDFs (with cited sources), tool calling (the AI can use a calculator, clock and unit converter), saved chat history, a side-by-side model arena and live speed stats. It's free, works offline, and your chats never leave your machine.

Built with **Python**, **Streamlit**, **Ollama** and **SQLite**, with automated tests.

<!-- Add a screenshot: save one as docs/screenshot.png, then uncomment the line below -->
<!-- ![MiniGPT screenshot](docs/screenshot.png) -->

```
your files → chunks → search (BM25) ─┐
                                     ↓
User prompt ──────────→ local LLM (Ollama) ⇄ tools (calculator, clock, units)
                                     ↓
                 chat memory (SQLite) → streamed reply with sources
```

## ✨ Features

| Feature | What it does |
|---|---|
| 📄 **Chat with your files** | Attach PDFs or text files with the 📎 in the message box and ask questions about them. Answers cite the page they came from, and say "I couldn't find that" instead of guessing |
| 🛠️ **Tool calling** | The model calls real Python functions (a safe calculator, the current date and time, and unit conversion) instead of guessing. Each tool call is shown under the answer |
| 💬 **Streaming chat** | Answers appear word by word, like ChatGPT |
| 🧠 **Conversation memory** | The bot remembers earlier messages. A slider controls how many it sees |
| 🗂️ **Saved chat history** | Every chat is stored in SQLite. Switch between chats in the sidebar, and they survive restarts |
| ⚔️ **Model arena** | Ask two models the same question and compare their answers and speed side by side |
| ⚡ **Live performance stats** | Tokens, response time and tokens/second under every reply |
| 🎭 **Personalities** | Assistant, coding tutor, interview coach, explain-like-I'm-5, or write your own system prompt |
| 🎛️ **Creativity control** | A temperature slider, from focused to creative |
| 🔄 **Regenerate** | Get a fresh answer to your last message |
| ⬇️ **Export** | Download any chat as a Markdown file |
| 🚀 **Starter prompts** | One-click suggestions on a new chat |

## 🛠️ Tech stack

- **[Streamlit](https://streamlit.io):** the web UI (chat components, streaming, sidebar)
- **[Ollama](https://ollama.com):** runs open models such as Qwen 3 and Gemma 3 locally
- **SQLite:** stores chat history and file chunks (Python's built-in `sqlite3`, no server needed)
- **[pypdf](https://pypdf.readthedocs.io):** reads text from PDFs
- **pytest:** 73 automated tests. The model is mocked, so tests run in about 2 seconds without Ollama

## 📁 Project structure

```
app.py               # Streamlit UI: chat page + model arena
minigpt/
  llm.py             # prompt building (memory), tool-calling loop, streaming, speed stats
  tools.py           # the tools: safe calculator, date & time, unit converter
  documents.py       # chat with files: PDF/text reading, chunking, BM25 search, cited prompts
  storage.py         # SQLite: chats, messages, documents and chunks tables
  formatting.py      # chat titles, Markdown export
tests/               # pytest tests for each module
```

The UI (`app.py`) is kept separate from the logic (`minigpt/`), so the core can be tested without a browser or a running model.

## 🚀 Setup

1. Install Ollama from [ollama.com/download](https://ollama.com/download) and start it.
2. Download one or two models (one time only):
   ```
   ollama pull qwen3:1.7b
   ollama pull gemma3:1b
   ```
3. Install the Python dependencies:
   ```
   pip install -r requirements.txt
   ```
4. Run the app:
   ```
   streamlit run app.py
   ```
   It opens at http://localhost:8501.

## 🧪 Running the tests

```
pip install -r requirements-dev.txt
python -m pytest
```

## ⚙️ How it works

1. **Memory:** messages are saved to SQLite. For each new prompt, `build_messages()` sends the system prompt plus the last *N* messages, so the model "remembers" the conversation.
2. **Streaming:** `ollama.chat(..., stream=True)` returns the reply in chunks, and Streamlit's `st.write_stream` shows them as they arrive.
3. **Tool calling:** the Python functions in `tools.py` are passed to the model. Ollama builds their schemas from the type hints and docstrings. When the model replies with a tool call instead of text, `stream_chat()` runs the function, adds the result to the conversation as a `tool` message, and asks the model again. It repeats until the model answers in plain text, with at most 5 rounds to stop runaway loops.
   - **Safety:** the calculator never uses `eval()`. It parses the expression with Python's `ast` module and allows only numbers, operators and whitelisted math functions, so code like `__import__('os')` is rejected.
   - **Robustness:** tool errors are returned to the model as text so it can recover, and invented arguments are ignored. Tools are switched on only for models that support them (qwen3 does, gemma3:1b doesn't).
4. **Chat with files (RAG):** an attached file is split into overlapping chunks of about 180 words, which are saved in SQLite with their page numbers. For each question, `search()` ranks the chunks with **BM25** (the classic search-engine formula), so no extra model or GPU is needed. The best 4 are numbered and wrapped around the question, with instructions to cite them and to reply "I couldn't find that in your files" when they don't contain the answer.
   - **Lesson from testing:** at first the excerpts went in the system prompt, and the 1.7B model invented an answer ("Lumen Cafe LLC") to a question the file didn't cover. Putting the excerpts and rules right next to the question fixed it, because small models pay most attention to the latest message.
5. **Choosing a model:** on a laptop RTX 3050 (4 GB), measured speeds were:

   | Model | Speed | Notes |
   |---|---|---|
   | qwen3:1.7b (default) | ~100 tok/s | fits in GPU memory, so answers are instant |
   | qwen3:4b | ~23 tok/s | a "Thinking" edition that reasons for ~30–60s before answering |
   | qwen3:8b | ~7 tok/s | too big for 4 GB, so 61% runs on the CPU |

   "Thinking" editions can't switch reasoning off. Asking them to makes Ollama mix the reasoning into the answer, so `always_thinks()` detects them, lets them think, streams only the answer, and the UI shows a "💭 thinking…" timer meanwhile.
6. **Speed stats:** Ollama's final chunk reports the token count and generation time, which the app turns into tokens/second.
7. **Arena:** the same prompt is sent to two models one after the other, and their answers and speeds are shown side by side.

## 🔭 Ideas to extend it

- Semantic search with an embedding model (e.g. `nomic-embed-text`), so questions match by meaning, not just shared words
- Search across all saved chats
- Voice input with Whisper
- Deploy with a cloud LLM API for a shareable link
