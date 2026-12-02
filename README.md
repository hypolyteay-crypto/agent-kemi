# AGENT KEMI

AGENT KEMI is a local-first AI agent for Windows, powered by Ollama. It can search text and Markdown documents you import, retrieve memories you have approved saving, and prepare local notes for your review. Documents and memory are stored in a local SQLite database; note files are written only after explicit approval.

The first slice is a local web interface and a versioned API bound to `127.0.0.1`. The agent runtime and tool contracts are separate from the interface so a future Android companion can use the same API. This MVP does not expose the service to your network or execute arbitrary shell commands.

## Run on Windows

Requirements: Python 3.10+ and [Ollama](https://ollama.com/) installed locally. Install a model that supports Ollama tool calling, for example:

```powershell
ollama pull qwen3:8b
```

From the repository folder:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python -m agent_kemi
```

Open [http://127.0.0.1:8765](http://127.0.0.1:8765). Keep Ollama running; select one of its installed models in the interface. The app does not download models automatically.

By default, the database and app-managed notes are kept under `%LOCALAPPDATA%\AgentKemi`. Set `AGENT_KEMI_DATA_DIR` to use another local directory. AGENT KEMI connects only to Ollama at `127.0.0.1:11434` and listens only on `127.0.0.1`.

## Optional: GPT via OpenAI

Configure `OPENAI_API_KEY` in your Windows environment before starting AGENT KEMI; restart the app after changing it. The key stays server-side and is not stored in the app database or sent to the browser. Choose **GPT via OpenAI** and a GPT model in the interface.

OpenAI is an external service. Before a GPT request, AGENT KEMI requires you to approve sending the conversation; if the agent retrieves local documents or memories, those excerpts are included too. API usage may incur OpenAI charges. Ollama remains the default and does not send prompts or local search results to OpenAI.

## Use

- Add `.txt` or `.md` files using the **+** button in the library. Files are read by the local app and indexed in SQLite FTS5; each document is limited to 500 KB.
- Ask Kemi to find information in your documents. Search results are returned to the model with their source filenames so it can cite them.
- Ask Kemi to remember a useful fact or prepare a note. Review the proposed content and choose **Enregistrer** / **Créer la note** or **Refuser**. No memory or note is written before approval.
- Saved memories remain on this device and can be retrieved in later conversations.
- GPT can use the same local-search and note tools, subject to the explicit OpenAI data-sharing approval above.

## Verify

```powershell
python -m pytest
```

The test suite uses a fake Ollama transport and temporary local databases; a running Ollama service is not required for automated tests.
