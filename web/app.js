const state = {
  messages: [],
  models: [],
  documents: [],
  allowExternalDataSharing: false,
  busy: false,
};
const providerName = "Google Gemini";
const byId = (id) => document.getElementById(id);
const chatForm = byId("chat-form");
const input = byId("message-input");
const sendButton = byId("send-button");
const modelSelect = byId("model-select");
const statusLine = byId("conversation-status");
const messagesView = byId("messages");
const welcome = byId("welcome");
let toastTimer;

async function api(path, options = {}) {
  const response = await fetch(path, {
    ...options,
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
  });
  const body = await response.json().catch(() => ({}));
  if (!response.ok) {
    const detail = body.detail;
    const message = typeof detail === "string"
      ? detail
      : Array.isArray(detail)
        ? detail.map((issue) => {
          const location = Array.isArray(issue.loc) ? issue.loc.filter((part) => part !== "body").join(".") : "";
          const description = issue.msg || JSON.stringify(issue);
          return location ? `${location} : ${description}` : description;
        }).join("; ")
        : detail && typeof detail === "object"
          ? detail.message || JSON.stringify(detail)
          : `La requête a échoué (${response.status}).`;
    throw new Error(message);
  }
  return body;
}

function showToast(message) {
  const toast = byId("toast");
  toast.textContent = message;
  toast.classList.add("visible");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => toast.classList.remove("visible"), 3200);
}

function setBusy(busy) {
  state.busy = busy;
  input.disabled = busy;
  sendButton.querySelector("span:first-child").textContent = busy ? "Un instant…" : "Envoyer";
  updateSendState();
}

function updateSendState() {
  sendButton.disabled = state.busy
    || !modelSelect.value
    || !state.allowExternalDataSharing;
}

async function loadProviders() {
  try {
    const result = await api("/api/v1/providers");
    const googleAI = result.providers.find((item) => item.id === "google_ai");
    byId("provider-label").textContent = googleAI?.available
      ? googleAI.label
      : "Gemini (clé API requise)";
  } catch (error) {
    byId("provider-label").textContent = "Google AI indisponible";
    showToast(error.message);
  }
}

function updateRemoteConsent() {
  byId("remote-consent-label").textContent =
    "Autoriser l’envoi de toute cette conversation, ainsi que des extraits de documents ou de mémoire utilisés, à Google AI. L’API peut entraîner des frais.";
  byId("composer-note-text").textContent = "Conversation envoyée à Google AI après confirmation";
}

async function loadModels() {
  const light = byId("model-light");
  try {
    const result = await api("/api/v1/models");
    state.models = result.models;
    modelSelect.replaceChildren();
    if (!state.models.length) {
      modelSelect.add(new Option("Aucun modèle disponible", ""));
      modelSelect.disabled = true;
      light.classList.add("offline");
      showToast(`Aucun modèle ${providerName} n’est disponible pour cette clé API.`);
      updateSendState();
      return;
    }
    state.models.forEach((model) => modelSelect.add(new Option(model, model)));
    modelSelect.disabled = false;
    light.classList.remove("offline");
  } catch (error) {
    modelSelect.replaceChildren(new Option("Fournisseur indisponible", ""));
    modelSelect.disabled = true;
    light.classList.add("offline");
    showToast(error.message);
  } finally {
    updateSendState();
  }
}

async function loadDocuments() {
  try {
    const result = await api("/api/v1/documents");
    state.documents = result.documents;
    const list = byId("document-list");
    list.replaceChildren();
    if (!state.documents.length) {
      const empty = document.createElement("p");
      empty.className = "empty-library";
      empty.textContent = "Votre bibliothèque est encore vide.";
      list.append(empty);
      return;
    }
    state.documents.forEach((item) => {
      const row = document.createElement("div");
      row.className = "document-item";
      const icon = document.createElement("span");
      icon.className = "document-icon";
      icon.textContent = "▤";
      icon.setAttribute("aria-hidden", "true");
      const name = document.createElement("span");
      name.className = "document-name";
      name.textContent = item.filename;
      name.title = `${item.chunks} passages indexés`;
      row.append(icon, name);
      list.append(row);
    });
  } catch (error) {
    showToast(error.message);
  }
}

async function loadPendingActions() {
  try {
    const result = await api("/api/v1/actions/pending");
    if (!result.actions.length) return;
    state.messages.push({
      role: "assistant",
      content: "Une action préparée précédemment attend votre décision.",
      pending_actions: result.actions,
    });
    renderMessages();
  } catch (error) {
    showToast(error.message);
  }
}

function addToolEvents(parent, events) {
  if (!events || !events.length) return;
  const line = document.createElement("div");
  line.className = "tool-line";
  events.forEach((event) => {
    const chip = document.createElement("span");
    chip.className = "tool-chip";
    const label = event.tool.replaceAll("_", " ");
    chip.textContent = event.status === "awaiting_approval"
      ? `À confirmer · ${label}`
      : event.status === "failed" ? `Échec · ${label}` : `Consulté · ${label}`;
    line.append(chip);
  });
  parent.append(line);
}

function createActionCard(action) {
  const card = document.createElement("section");
  card.className = "action-card";
  const kicker = document.createElement("p");
  kicker.className = "action-kicker";
  kicker.textContent = action.kind === "save_memory" ? "Mémoire locale" : "Action proposée";
  const title = document.createElement("h3");
  title.className = "action-title";
  title.textContent = action.title;
  const preview = document.createElement("pre");
  preview.className = "action-preview";
  preview.textContent = action.preview;
  const buttons = document.createElement("div");
  buttons.className = "action-buttons";
  const approve = document.createElement("button");
  approve.className = "approve";
  approve.type = "button";
  approve.textContent = action.kind === "save_memory" ? "Enregistrer" : "Créer la note";
  const reject = document.createElement("button");
  reject.type = "button";
  reject.textContent = "Refuser";
  const result = document.createElement("p");
  result.className = "action-state";
  result.hidden = true;
  const finish = (text, status) => {
    action.status = status;
    action.result_text = text;
    buttons.replaceChildren();
    result.textContent = text;
    result.hidden = false;
  };
  if (action.status !== "pending") {
    result.textContent = action.result_text || (action.status === "approved" ? "Action approuvée." : "Action refusée.");
    card.append(kicker, title, preview, result);
    return card;
  }
  approve.addEventListener("click", async () => {
    approve.disabled = true;
    reject.disabled = true;
    try {
      const outcome = await api(`/api/v1/actions/${encodeURIComponent(action.id)}/approve`, { method: "POST" });
      finish(action.kind === "create_note" ? `Note créée dans ${outcome.path}` : "Souvenir enregistré sur cet appareil.", "approved");
    } catch (error) {
      approve.disabled = false;
      reject.disabled = false;
      showToast(error.message);
    }
  });
  reject.addEventListener("click", async () => {
    approve.disabled = true;
    reject.disabled = true;
    try {
      await api(`/api/v1/actions/${encodeURIComponent(action.id)}/reject`, { method: "POST" });
      finish("Action refusée. Aucun changement effectué.", "rejected");
    } catch (error) {
      approve.disabled = false;
      reject.disabled = false;
      showToast(error.message);
    }
  });
  buttons.append(approve, reject);
  card.append(kicker, title, preview, buttons, result);
  return card;
}

function renderMessages() {
  welcome.hidden = state.messages.length > 0;
  messagesView.replaceChildren();
  state.messages.forEach((message) => {
    const entry = document.createElement("article");
    entry.className = `message ${message.role}`;
    const avatar = document.createElement("span");
    avatar.className = "message-avatar";
    avatar.textContent = message.role === "assistant" ? "k" : "vous";
    avatar.setAttribute("aria-hidden", "true");
    const body = document.createElement("div");
    body.className = "message-body";
    const meta = document.createElement("div");
    meta.className = "message-meta";
    meta.textContent = message.role === "assistant" ? "KEMI" : "VOUS";
    const text = document.createElement("div");
    text.className = "message-text";
    text.textContent = message.content;
    body.append(meta, text);
    addToolEvents(body, message.tool_events);
    entry.append(avatar, body);
    messagesView.append(entry);
    (message.pending_actions || []).forEach((action) => messagesView.append(createActionCard(action)));
  });
  messagesView.scrollTop = messagesView.scrollHeight;
}

async function sendMessage(content) {
  const model = modelSelect.value;
  if (!model) {
    showToast("Choisissez un modèle avant de commencer.");
    return;
  }
  if (!state.allowExternalDataSharing) {
    showToast("Confirmez d’abord le partage des données avec Google AI.");
    return;
  }
  setBusy(true);
  statusLine.textContent = "Kemi réfléchit…";
  try {
    const conversation = [...state.messages, { role: "user", content }];
    const result = await api("/api/v1/chat", {
      method: "POST",
      body: JSON.stringify({
        model,
        messages: conversation,
        allow_external_data_sharing: state.allowExternalDataSharing,
      }),
    });
    state.messages.push(conversation.at(-1));
    state.messages.push({
      role: "assistant",
      content: result.reply,
      tool_events: result.tool_events,
      pending_actions: result.pending_actions,
    });
    renderMessages();
    statusLine.textContent = "";
  } catch (error) {
    input.value = content;
    statusLine.textContent = error.message;
    showToast(error.message);
  } finally {
    setBusy(false);
    input.focus();
  }
}

chatForm.addEventListener("submit", (event) => {
  event.preventDefault();
  const content = input.value.trim();
  if (!content || state.busy) return;
  input.value = "";
  sendMessage(content);
});

input.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    chatForm.requestSubmit();
  }
});

document.querySelectorAll(".suggestion").forEach((button) => {
  button.addEventListener("click", () => sendMessage(button.dataset.prompt));
});

byId("remote-consent-check").addEventListener("change", (event) => {
  state.allowExternalDataSharing = event.target.checked;
  updateSendState();
});

modelSelect.addEventListener("change", updateSendState);
byId("add-document").addEventListener("click", () => byId("document-picker").click());
byId("document-picker").addEventListener("change", async (event) => {
  const files = Array.from(event.target.files || []);
  for (const file of files) {
    try {
      const content = await file.text();
      await api("/api/v1/documents", {
        method: "POST",
        body: JSON.stringify({ filename: file.name, content }),
      });
      showToast(`${file.name} ajouté à votre bibliothèque.`);
    } catch (error) {
      showToast(`${file.name} : ${error.message}`);
    }
  }
  event.target.value = "";
  await loadDocuments();
});

updateRemoteConsent();
loadProviders().then(loadModels);
loadDocuments();
loadPendingActions();
