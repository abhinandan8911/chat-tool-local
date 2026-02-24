# Chat with Files & Web

Streamlit app to chat with uploaded documents (PDF, Word, Excel) and the web using local **qwen3:8b** via Ollama. The model answers from your documents when possible and can use web search for up-to-date information when needed.

## Features

- **File uploads**: PDF (`.pdf`), Word (`.docx`), Excel (`.xlsx`) via sidebar
- **Document context**: All uploaded content is converted to searchable text and sent as system context
- **Web search**: Optional `ollama.web_search` tool; model decides when to search (e.g. "latest info" or when the answer isn’t in the docs)
- **Streaming**: Thinking and response stream in real time
- **M1 Max**: `num_ctx=32768` for large documents and search results

## Prerequisites

- [Ollama](https://ollama.com/download) installed and running
- Model pulled: `ollama pull qwen3:8b`
- For web search: Ollama API key (create at [ollama.com/settings/keys](https://ollama.com/settings/keys))

## Setup

1. **Clone and enter the project**
   ```bash
   cd chat-tool-local
   ```

2. **Create a virtual environment (recommended)**
   ```bash
   python -m venv .venv
   source .venv/bin/activate   # Windows: .venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure API key (for web search)**  
   Create a `.env` file in the project root (do not commit it):
   ```bash
   OLLAMA_API_KEY=your_key_here
   ```
   Ensure `.env` is listed in `.gitignore`.

## Run

```bash
streamlit run main.py
```

Open the URL shown in the terminal (e.g. http://localhost:8501). Upload files in the sidebar, then ask questions in the chat. Request "latest info" or ask about things not in your documents to trigger web search when appropriate.

## Project layout

- `main.py` – Single-file Streamlit app (file extraction, chat UI, streaming, web search tool)
- `requirements.txt` – Python dependencies
- `.env` – Local API key (gitignored)

## License

MIT
