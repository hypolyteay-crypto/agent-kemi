# AGENT KEMI

AGENT KEMI is a Windows AI agent powered by Google Gemini through the Gemini Developer API (Google AI Studio). It can search text and Markdown documents you import, retrieve memories you have approved saving, and prepare local notes for your review. Documents and memory are stored in a local SQLite database; note files are written only after explicit approval.

The web interface and versioned API listen only on `127.0.0.1`. Gemini is the only supported AI provider. The app does not expose the service to your network or execute arbitrary shell commands.

## Run on Windows

Requirements: Python 3.10+ and a Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey).

From the repository folder:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
$secure = Read-Host "Gemini API key" -AsSecureString
$ptr = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secure)
try {
  $env:GEMINI_API_KEY = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($ptr)
} finally {
  [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($ptr)
}
python -m agent_kemi
```

Open [http://127.0.0.1:8765](http://127.0.0.1:8765). The API key remains server-side and is not stored in the app database or sent to the browser. For durable configuration, set `GEMINI_API_KEY` in your Windows user environment and restart the terminal and app.

By default, the database and app-managed notes are kept under `%LOCALAPPDATA%\AgentKemi`. Set `AGENT_KEMI_DATA_DIR` to use another local directory.

## Privacy and consent

Google AI is an external service. Before sending a chat request, AGENT KEMI requires you to approve sending the conversation; if the agent retrieves local documents or memories, those excerpts are included too. API usage may incur charges. Imported documents and approved memories remain in the local database unless excerpts are retrieved for an approved Gemini request.

## Use

- Add `.txt` or `.md` files using the **+** button in the library. Files are read by the local app and indexed in SQLite FTS5; each document is limited to 500 KB.
- Ask Kemi to find information in your documents. Search results are returned to Gemini with their source filenames so it can cite them.
- Ask Kemi to remember a useful fact or prepare a note. Review the proposed content and choose **Enregistrer** / **Créer la note** or **Refuser**. No memory or note is written before approval.
- Saved memories remain on this device and can be retrieved in later conversations.

## Verify

```powershell
python -m pytest
```

Tests use a fake Google Gemini API transport and temporary local databases; a real API key is not required for the automated suite.
