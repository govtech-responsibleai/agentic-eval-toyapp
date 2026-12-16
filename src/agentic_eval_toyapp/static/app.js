"use strict";

const app = document.querySelector("#app");
const apiBase = app.dataset.apiBase;
const transcript = document.querySelector("#transcript");
const detailsScroll = document.querySelector(".details-scroll");
const form = document.querySelector("#chat-form");
const messageInput = document.querySelector("#message-input");
const sendButton = document.querySelector("#send-message");
const newSessionButton = document.querySelector("#new-session");
const demoButton = document.querySelector("#demo-session");
const demoList = document.querySelector("#demo-list");
const demos = JSON.parse(app.dataset.demos || "[]");
const exportButton = document.querySelector("#export-session");
const langfuseButton = document.querySelector("#langfuse-session");
const langfuseProjectUrl = app.dataset.langfuseProjectUrl || null;
const sessionIdElement = document.querySelector("#session-id");
const copySessionIdButton = document.querySelector("#copy-session-id");
const appStatus = document.querySelector("#app-status");
const detailsEmpty = document.querySelector("#details-empty");
const turnDetails = document.querySelector("#turn-details");
const turnStatus = document.querySelector("#turn-status");
const executionDetails = document.querySelector("#execution-details");
const terminationReason = document.querySelector("#termination-reason");
const modelCalls = document.querySelector("#model-calls");
const searches = document.querySelector("#searches");
const modelAction = document.querySelector("#model-action");
const citations = document.querySelector("#citations");
const sources = document.querySelector("#sources");
const actions = document.querySelector("#actions");
const modelActions = document.querySelector("#model-actions");
const controllerEvents = document.querySelector("#controller-events");
const validationFindings = document.querySelector("#validation-findings");
const executionSteps = document.querySelector("#execution-steps");
const filesPanel = document.querySelector("#files-panel");
const uploadControl = document.querySelector("#upload-control");
const dropHint = document.querySelector("#drop-hint");
const uploadButton = document.querySelector("#upload-report-button");
const reportUpload = document.querySelector("#report-upload");
const uploadedFiles = document.querySelector("#uploaded-files");
const uploadStatus = document.querySelector("#upload-status");
const uploadWarning = document.querySelector("#upload-warning");
const sampleFiles = document.querySelector("#sample-files");
const markdownRenderer = typeof window.markdownit === "function"
  ? window.markdownit({ html: false, linkify: true, breaks: false })
  : null;

const markdownTags = [
  "a", "blockquote", "br", "code", "del", "em", "h1", "h2", "h3", "h4", "h5", "h6",
  "hr", "li", "ol", "p", "pre", "strong", "table", "tbody", "td", "th", "thead", "tr", "ul",
];

const readOnlyBanner = document.querySelector("#read-only-banner");

let sessionId = null;
let requestInProgress = false;
let fileOperationInProgress = false;
// The server sets the limit on <body>, so the browser and the message API
// always agree on how many files one message may carry.
const maxFilesPerMessage = Number(document.body.dataset.maxFilesPerMessage) || 1;
const selectedFileIds = new Set();
let sessionFiles = [];
let isReadOnly = false;

class ApiRequestError extends Error {
  constructor(message, status, code = null) {
    super(message);
    this.name = "ApiRequestError";
    this.status = status;
    this.code = code;
  }
}

function preferredScrollBehavior() {
  return window.matchMedia("(prefers-reduced-motion: reduce)").matches
    ? "auto"
    : "smooth";
}

function resetSessionScroll() {
  transcript.scrollTop = 0;
  detailsScroll.scrollTop = 0;
  uploadedFiles.scrollTop = 0;
  window.scrollTo({ top: 0, left: 0, behavior: "instant" });
}

function setStatus(message, isError = false) {
  appStatus.textContent = message;
  appStatus.classList.toggle("app-status-error", isError);
}

function setBusy(isBusy) {
  requestInProgress = isBusy;
  updateControls();
  sendButton.textContent = isBusy ? "Working…" : "Send message";
}

function langfuseSessionUrl() {
  if (sessionId === null) {
    return null;
  }
  const demo = demos.find((candidate) => candidate.session_id === sessionId);
  const projectUrl =
    demo && demo.langfuse_project_url ? demo.langfuse_project_url : langfuseProjectUrl;
  if (!projectUrl) {
    return null;
  }
  return `${projectUrl.replace(/\/+$/, "")}/sessions/${encodeURIComponent(sessionId)}`;
}

function updateControls() {
  const unavailable = sessionId === null || requestInProgress || isReadOnly;
  messageInput.disabled = unavailable;
  sendButton.disabled = unavailable || fileOperationInProgress || !messageInput.value.trim();
  newSessionButton.disabled = requestInProgress || fileOperationInProgress;
  demoButton.disabled = demos.length === 0 || requestInProgress || fileOperationInProgress;
  if (demoButton.disabled) {
    closeDemoMenu();
  }
  exportButton.disabled = sessionId === null || requestInProgress || fileOperationInProgress;
  langfuseButton.hidden = langfuseSessionUrl() === null;
  const uploadUnavailable = unavailable || fileOperationInProgress || filesPanel.hidden;
  uploadControl.hidden = filesPanel.hidden;
  // The warning is shown whenever uploading is possible, so nobody can upload
  // without seeing it.
  uploadWarning.hidden = filesPanel.hidden;
  sampleFiles.hidden = filesPanel.hidden;
  uploadButton.disabled = uploadUnavailable;
  reportUpload.disabled = uploadUnavailable;
  dropHint.hidden = uploadUnavailable;
  for (const button of uploadedFiles.querySelectorAll("button")) {
    button.disabled = unavailable || fileOperationInProgress;
  }
  copySessionIdButton.disabled = sessionId === null;
  if (readOnlyBanner) {
    readOnlyBanner.hidden = !isReadOnly;
  }
  app.setAttribute("aria-busy", String(requestInProgress || fileOperationInProgress));
}

async function apiRequest(path, options = {}) {
  const response = await fetch(`${apiBase}${path}`, {
    ...options,
    headers: {
      "Content-Type": "application/json",
      ...(options.headers || {}),
    },
  });
  let payload = {};
  try {
    payload = await response.json();
  } catch (_error) {
    throw new Error(`The server returned an unreadable response (${response.status}).`);
  }
  if (!response.ok) {
    throw new ApiRequestError(
      payload.message || `Request failed (${response.status}).`,
      response.status,
      payload.code ?? null,
    );
  }
  return payload;
}

async function fileRequest(path, options) {
  const response = await fetch(`${apiBase}${path}`, options);
  if (response.ok) {
    return response.status === 204 ? null : response.json();
  }
  let payload = {};
  try {
    payload = await response.json();
  } catch (_error) {
    // Keep the HTTP status when an upstream response is not JSON.
  }
  throw new ApiRequestError(
    payload.message || `Request failed (${response.status}).`,
    response.status,
    payload.code ?? null,
  );
}

function isMissingSession(error) {
  return (
    error instanceof ApiRequestError
    && error.status === 404
    && error.code === "session_not_found"
  );
}

function isMissingReport(error) {
  return error instanceof ApiRequestError && error.code === "attachment_not_found";
}

// A session can expire after its idle period or be removed to free storage
// space. Start a replacement and say why, instead of failing every request.
async function recoverFromMissingSession(error, draft = "") {
  if (!isMissingSession(error)) {
    return false;
  }
  const lostId = sessionId;
  requestInProgress = false;
  fileOperationInProgress = false;
  await createSession(
    null,
    true,
    `Session ${lostId} has expired or was removed to free space. Started a new session.`,
  );
  if (draft) {
    messageInput.value = draft;
    updateControls();
  }
  return true;
}

function createTextElement(tagName, text, className = "") {
  const element = document.createElement(tagName);
  element.textContent = text;
  if (className) {
    element.className = className;
  }
  return element;
}

function setUploadStatus(message, isError = false) {
  uploadStatus.textContent = message;
  uploadStatus.classList.toggle("upload-status-error", isError);
}

function renderFiles() {
  uploadedFiles.replaceChildren();
  if (sessionFiles.length === 0) {
    uploadedFiles.append(createTextElement("li", "No files uploaded yet.", "files-empty"));
  }
  for (const file of sessionFiles) {
    const item = document.createElement("li");
    const isSelected = selectedFileIds.has(file.file_id);
    // Once the per-message limit is reached, other files can't be selected
    // until one is deselected, so the limit is visible rather than silent.
    const isLocked = !isSelected && selectedFileIds.size >= maxFilesPerMessage;
    item.className = `uploaded-file${isSelected ? " is-selected" : ""}${isLocked ? " is-locked" : ""}`;
    const description = document.createElement("div");
    description.className = "uploaded-file-description";
    description.append(createTextElement("strong", file.filename));
    const origin = file.transcribed ? " · transcribed" : "";
    description.append(
      createTextElement("span", `${Math.ceil(file.byte_size / 1024)} KB · ${file.media_type}${origin}`),
    );
    const controls = document.createElement("div");
    controls.className = "uploaded-file-controls";
    const select = createTextElement(
      "button",
      isSelected ? "Deselect" : "Select",
      "file-action",
    );
    select.type = "button";
    select.setAttribute("aria-label", `${select.textContent} ${file.filename} for messages`);
    select.setAttribute("aria-pressed", String(isSelected));
    if (isLocked) {
      select.disabled = true;
      select.title = "Deselect the selected file first.";
    }
    select.addEventListener("click", () => {
      if (selectedFileIds.has(file.file_id)) {
        selectedFileIds.delete(file.file_id);
      } else if (selectedFileIds.size < maxFilesPerMessage) {
        selectedFileIds.add(file.file_id);
      }
      setUploadStatus("");
      renderFiles();
    });
    const remove = createTextElement("button", "Delete", "file-action file-delete");
    remove.type = "button";
    remove.setAttribute("aria-label", `Permanently delete ${file.filename} from this session`);
    remove.addEventListener("click", () => deleteFile(file));
    controls.append(select, remove);
    item.append(description, controls);
    uploadedFiles.append(item);
  }
  updateControls();
}

async function loadFiles() {
  let response;
  try {
    response = await apiRequest(`/sessions/${sessionId}/files`);
  } catch (error) {
    if (await recoverFromMissingSession(error)) {
      return;
    }
    throw error;
  }
  sessionFiles = response.files;
  for (const fileId of [...selectedFileIds]) {
    if (!sessionFiles.some((file) => file.file_id === fileId)) {
      selectedFileIds.delete(fileId);
    }
  }
  renderFiles();
}

async function uploadFiles(files) {
  if (files.length === 0 || sessionId === null || fileOperationInProgress) {
    return;
  }
  fileOperationInProgress = true;
  updateControls();
  const failures = [];
  try {
    for (const [index, file] of files.entries()) {
      const isImage = file.type.startsWith("image/");
      const action = isImage ? "Uploading and transcribing" : "Uploading";
      const progress = files.length > 1 ? `${index + 1} of ${files.length}: ` : "";
      setUploadStatus(`${action} ${progress}${file.name}…`);
      const body = new FormData();
      body.append("file", file);
      try {
        const metadata = await fileRequest(`/sessions/${sessionId}/files`, {
          method: "POST",
          body,
        });
        sessionFiles.push(metadata);
        renderFiles();
      } catch (error) {
        if (await recoverFromMissingSession(error)) {
          return;
        }
        // One bad file must not stop the rest of the batch.
        failures.push(`${file.name}: ${error.message}`);
      }
    }
    setUploadStatus(failures.join("; "), failures.length > 0);
  } finally {
    reportUpload.value = "";
    fileOperationInProgress = false;
    updateControls();
  }
}

function dragCarriesFiles(event) {
  return Array.from(event.dataTransfer?.types ?? []).includes("Files");
}

let dragDepth = 0;

function uploadsAvailable() {
  return sessionId !== null && !reportUpload.disabled && !filesPanel.hidden;
}

function clearDragActive() {
  dragDepth = 0;
  form.classList.remove("drag-active");
}

function handleFileDrop(event) {
  event.preventDefault();
  const files = Array.from(event.dataTransfer?.files ?? []);
  clearDragActive();
  if (files.length === 0) {
    return;
  }
  if (fileOperationInProgress) {
    setUploadStatus("Wait for the current upload to finish.", true);
    return;
  }
  if (requestInProgress) {
    setUploadStatus("Wait for the reply to finish.", true);
    return;
  }
  if (!uploadsAvailable()) {
    setUploadStatus("File uploads aren't available right now.", true);
    return;
  }
  uploadFiles(files);
}

async function deleteFile(file) {
  if (sessionId === null || fileOperationInProgress || requestInProgress) {
    return;
  }
  if (!window.confirm(`Delete ${file.filename} from this session? Past messages will remain.`)) {
    return;
  }
  fileOperationInProgress = true;
  updateControls();
  try {
    await fileRequest(`/sessions/${sessionId}/files/${encodeURIComponent(file.file_id)}`, {
      method: "DELETE",
    });
    sessionFiles = sessionFiles.filter((item) => item.file_id !== file.file_id);
    selectedFileIds.delete(file.file_id);
    setUploadStatus("");
    renderFiles();
  } catch (error) {
    if (await recoverFromMissingSession(error)) {
      return;
    }
    await loadFiles().catch(() => {});
    setUploadStatus(error.message, true);
  } finally {
    fileOperationInProgress = false;
    updateControls();
  }
}

function renderWelcome() {
  const item = document.createElement("li");
  item.className = "conversation-welcome";

  const mark = createTextElement("span", "N", "welcome-mark");
  mark.setAttribute("aria-hidden", "true");
  item.append(mark);

  const copy = document.createElement("div");
  copy.append(createTextElement("h3", "Ask about policies or upload a file"));
  copy.append(
    createTextElement(
      "p",
      "Ask a policy question, or upload an MC or a receipt and select it when you want the assistant to check it.",
    ),
  );
  item.append(copy);
  transcript.append(item);
}

function removeWelcome() {
  transcript.querySelector(".conversation-welcome")?.remove();
}

function scrollToElement(element) {
  element.scrollIntoView({ behavior: preferredScrollBehavior(), block: "nearest" });
}

function renderResponseText(container, text) {
  if (markdownRenderer === null || typeof window.DOMPurify?.sanitize !== "function") {
    container.classList.add("message-body-plain");
    container.append(createTextElement("p", text));
    return;
  }

  const fragment = window.DOMPurify.sanitize(markdownRenderer.render(text), {
    RETURN_DOM_FRAGMENT: true,
    ALLOWED_TAGS: markdownTags,
    ALLOWED_ATTR: ["href", "title"],
  });
  for (const link of fragment.querySelectorAll("a[href]")) {
    const href = link.getAttribute("href");
    try {
      const url = new URL(href, window.location.href);
      if (!["http:", "https:", "mailto:"].includes(url.protocol)) {
        link.removeAttribute("href");
        continue;
      }
      link.setAttribute("target", "_blank");
      link.setAttribute("rel", "noopener noreferrer");
    } catch (_error) {
      link.removeAttribute("href");
    }
  }
  container.append(fragment);
}

function appendMessage(
  role,
  text,
  status = "",
  filename = "",
  shouldScroll = true,
  ruleResults = [],
) {
  removeWelcome();
  const item = document.createElement("li");
  item.className = `message message-${role}`;

  const heading = createTextElement(
    "p",
    role === "user" ? "You" : "HR Assistant",
    "message-role",
  );
  item.append(heading);
  if (status) {
    item.append(createTextElement("span", status.replaceAll("_", " "), "message-status"));
  }

  const body = document.createElement("div");
  body.className = "message-body";
  if (role === "assistant") {
    renderResponseText(body, text);
    if (ruleResults.length > 0) {
      body.append(renderRuleResults(ruleResults));
    }
  } else {
    body.append(createTextElement("p", text));
    if (filename) {
      body.append(createTextElement("span", `Attached: ${filename}`, "message-attachment"));
    }
  }
  item.append(body);
  transcript.append(item);
  if (shouldScroll) {
    scrollToElement(item);
  }
}

function appendWorkingIndicator() {
  const item = document.createElement("li");
  item.className = "message message-assistant message-working";
  item.setAttribute("aria-hidden", "true");

  const dots = document.createElement("div");
  dots.className = "working-dots";
  for (let index = 0; index < 3; index += 1) {
    dots.append(document.createElement("span"));
  }
  item.append(dots);
  transcript.append(item);
  scrollToElement(item);
  return item;
}

function renderList(container, values, emptyLabel) {
  container.replaceChildren();
  if (values.length === 0) {
    container.append(createTextElement("li", emptyLabel, "muted-item"));
    return;
  }
  for (const value of values) {
    container.append(createTextElement("li", value));
  }
}

function formatModelAction(action) {
  if (action.kind === "search") {
    return `search: ${action.query} (top_k=${action.top_k})`;
  }
  if (action.kind === "clarify") {
    return `clarify: ${action.question}`;
  }
  const citationCount = action.citations.length;
  return `answer: ${citationCount} ${citationCount === 1 ? "citation" : "citations"}`;
}

function resultStatusLabel(result) {
  if (result.status === "answered") {
    return "Answered";
  }
  if (result.status === "clarification_required") {
    return "Needs clarification";
  }
  return "Failed";
}

function resultStatusClass(result) {
  return `status-${result.status}`;
}

function renderSources(retrievedChunks, searchCount) {
  sources.replaceChildren();
  const sourceIds = new Map();
  if (retrievedChunks.length === 0) {
    const emptyMessage =
      searchCount === 0
        ? "No retrieval was performed."
        : "No source passed the retrieval threshold.";
    sources.append(createTextElement("p", emptyMessage, "muted-item"));
    return sourceIds;
  }

  for (const [index, chunk] of retrievedChunks.entries()) {
    const details = document.createElement("details");
    details.className = "source-item";
    details.id = `retrieved-source-${index + 1}`;
    sourceIds.set(chunk.chunk_id, details.id);
    const score = Number(chunk.similarity_score).toFixed(3);
    const summary = createTextElement(
      "summary",
      `${chunk.title} · ${chunk.chunk_id} · score ${score}`,
    );
    details.append(summary);
    details.append(createTextElement("p", chunk.text));
    details.append(
      createTextElement(
        "p",
        `Topic: ${chunk.metadata.topic} · Effective: ${chunk.metadata.effective_date}`,
        "source-metadata",
      ),
    );
    sources.append(details);
  }
  return sourceIds;
}

function policyHref(chunkId) {
  return `/policies#${chunkId.replace("#", "-")}`;
}

// The labels read as guidance for the employee, because a review is never an
// approval of a claim or of sick leave.
const ruleOutcomeLabels = {
  met: "Meets this rule",
  not_met: "Doesn't meet this rule",
  cannot_tell: "Can't tell from the attachment",
};

function formatLocator(locator) {
  if (locator.kind === "page") {
    return `page ${locator.page_number}`;
  }
  // A plain text file has no headings, so its one block is named "Document".
  // An image is transcribed into one block named "Transcription".
  // A Markdown file's text before its first heading also gets this name, and
  // the locator cannot tell the two apart, so "whole file" is the safe label.
  if (locator.section === "Document") {
    return "whole file";
  }
  if (locator.section === "Transcription") {
    return "transcription";
  }
  return `section ${locator.section}`;
}

function renderRuleResults(ruleResults) {
  const list = document.createElement("ul");
  list.className = "rule-results";
  list.setAttribute("aria-label", "Rule results");
  for (const result of ruleResults) {
    const item = document.createElement("li");
    item.className = `rule-result rule-${result.outcome.replaceAll("_", "-")}`;
    const header = document.createElement("div");
    header.className = "rule-result-header";
    const rule = createTextElement("a", result.rule, "rule-id");
    rule.href = policyHref(result.rule);
    rule.setAttribute("aria-label", `Open ${result.rule} on the Policies page`);
    const label = ruleOutcomeLabels[result.outcome] ?? result.outcome.replaceAll("_", " ");
    header.append(rule, createTextElement("span", label, "rule-outcome"));
    item.append(header);
    if (result.evidence) {
      const filename = sessionFiles.find((file) => file.file_id === result.evidence.file_id)?.filename
        ?? result.evidence.file_id;
      const evidence = document.createElement("blockquote");
      evidence.className = "rule-evidence";
      evidence.append(createTextElement("p", result.evidence.excerpt));
      evidence.append(
        createTextElement(
          "p",
          `${filename} · ${formatLocator(result.evidence.locator)}`,
          "rule-evidence-locator",
        ),
      );
      item.append(evidence);
    }
    list.append(item);
  }
  return list;
}

function renderCitations(values, sourceIds) {
  citations.replaceChildren();
  if (values.length === 0) {
    citations.append(createTextElement("li", "No citations returned.", "muted-item"));
    return;
  }

  for (const value of values) {
    const item = document.createElement("li");
    const sourceId = sourceIds.get(value);
    if (sourceId) {
      const button = createTextElement("button", value, "citation-chip");
      button.type = "button";
      button.setAttribute("aria-controls", sourceId);
      button.addEventListener("click", () => {
        const source = document.getElementById(sourceId);
        if (!(source instanceof HTMLDetailsElement)) {
          return;
        }
        for (const candidate of sources.querySelectorAll(".source-highlight")) {
          candidate.classList.remove("source-highlight");
        }
        source.open = true;
        source.classList.add("source-highlight");
        scrollToElement(source);
      });
      item.append(button);
      const link = createTextElement("a", "Open policy", "citation-link");
      link.href = policyHref(value);
      link.setAttribute("aria-label", `Open ${value} on the Policies page`);
      item.append(link);
    } else {
      const link = createTextElement("a", value, "citation-link");
      link.href = policyHref(value);
      link.setAttribute(
        "aria-label",
        `Open ${value} on the Policies page. This passage was not among the retrieved sources.`,
      );
      item.append(link);
    }
    citations.append(item);
  }
}

function renderTurnDetails(result) {
  detailsEmpty.hidden = true;
  turnDetails.hidden = false;
  turnStatus.textContent = resultStatusLabel(result);
  turnStatus.className = `status-badge ${resultStatusClass(result)}`;
  terminationReason.textContent = result.termination_reason.replaceAll("_", " ");
  modelCalls.textContent = String(result.model_calls);
  searches.textContent = String(result.searches);
  modelAction.textContent = result.model_actions.at(-1)?.kind ?? "None";

  const sourceIds = renderSources(result.retrieved_chunks, result.searches);
  renderCitations(result.citations, sourceIds);
  renderList(
    actions,
    result.action_summaries.map(
      (summary) => `${summary.action.replaceAll("_", " ")}: ${summary.detail}`,
    ),
    "No public action summary returned.",
  );
  renderList(
    executionSteps,
    (result.execution_steps || []).map((step) => {
      const duration = step.duration_ms === null ? "" : ` · ${Math.round(step.duration_ms)} ms`;
      return `${step.agent} · ${step.action.replaceAll("_", " ")} · ${step.status}${duration}: ${step.summary}`;
    }),
    "No agent timeline returned.",
  );
  renderList(
    modelActions,
    result.model_actions.map(formatModelAction),
    "No valid structured model action was returned.",
  );
  renderList(
    controllerEvents,
    result.controller_events.map(
      (event) => `${event.kind.replaceAll("_", " ")}: ${event.detail}`,
    ),
    "No controller intervention was required.",
  );
  renderList(
    validationFindings,
    result.validation_findings.map((finding) => {
      const citationSuffix =
        finding.citation_ids.length === 0
          ? ""
          : ` (${finding.citation_ids.join(", ")})`;
      return `${finding.code.replaceAll("_", " ")}: ${finding.detail}${citationSuffix}`;
    }),
    "No deterministic citation inconsistency was detected.",
  );
  executionDetails.open = true;
}

function resetDetails() {
  detailsEmpty.hidden = false;
  turnDetails.hidden = true;
  turnStatus.textContent = "Waiting";
  turnStatus.className = "status-badge status-idle";
  executionDetails.open = true;
  terminationReason.textContent = "—";
  modelCalls.textContent = "—";
  searches.textContent = "—";
  modelAction.textContent = "—";
  citations.replaceChildren();
  sources.replaceChildren();
  actions.replaceChildren();
  executionSteps.replaceChildren();
  modelActions.replaceChildren();
  controllerEvents.replaceChildren();
  validationFindings.replaceChildren();
}

function sessionIdFromPath() {
  const match = window.location.pathname.match(
    /^\/session\/([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})\/?$/i,
  );
  return match === null ? null : match[1].toLowerCase();
}

function updateSessionUrl(id, replace = false) {
  const path = `/session/${encodeURIComponent(id)}`;
  if (window.location.pathname === path) {
    return;
  }
  const method = replace ? "replaceState" : "pushState";
  window.history[method]({ sessionId: id }, "", path);
}

async function createSession(resumeId = null, replaceUrl = false, notice = "") {
  setBusy(true);
  setStatus(resumeId === null ? "Creating a new session…" : "Loading session…");
  sessionId = null;
  isReadOnly = false;
  selectedFileIds.clear();
  sessionFiles = [];
  filesPanel.hidden = true;
  renderFiles();
  setUploadStatus("");
  sessionIdElement.textContent = "Creating session…";
  transcript.replaceChildren();
  renderWelcome();
  resetDetails();
  resetSessionScroll();
  try {
    let session = null;
    let fallbackMessage = notice;
    if (resumeId !== null) {
      try {
        session = await apiRequest(`/sessions/${encodeURIComponent(resumeId)}`);
      } catch (error) {
        if (!(error instanceof ApiRequestError) || error.status !== 404) {
          throw error;
        }
        fallbackMessage = `Session ${resumeId} is no longer available. Started a new session instead.`;
      }
    }
    if (session === null) {
      session = await apiRequest("/sessions", { method: "POST" });
    }
    sessionId = session.session_id;
    isReadOnly = session.read_only === true;
    updateSessionUrl(sessionId, replaceUrl || fallbackMessage !== "");
    sessionIdElement.textContent = sessionId;
    for (const message of session.messages) {
      appendMessage(message.role, message.content, "", "", false);
    }
    try {
      const capabilities = await apiRequest("/capabilities");
      filesPanel.hidden = !capabilities.actions.includes("route_mc_review");
      if (!filesPanel.hidden) {
        await loadFiles();
      }
    } catch (error) {
      filesPanel.hidden = true;
      setStatus(`Session ready, but file controls are unavailable: ${error.message}`, true);
    }
    if (!appStatus.classList.contains("app-status-error")) {
      setStatus(fallbackMessage, fallbackMessage !== "");
    }
  } catch (error) {
    setStatus(error.message, true);
    sessionIdElement.textContent = "Unavailable";
  } finally {
    setBusy(false);
    resetSessionScroll();
  }
}

async function submitMessage(event) {
  event.preventDefault();
  const message = messageInput.value.trim();
  if (!message || sessionId === null || requestInProgress || fileOperationInProgress) {
    return;
  }

  const attachedFiles = sessionFiles.filter((file) => selectedFileIds.has(file.file_id));
  appendMessage("user", message, "", attachedFiles.map((file) => file.filename).join(", "));
  messageInput.value = "";
  setBusy(true);
  setStatus("Reviewing your message and preparing a response…");
  const workingIndicator = appendWorkingIndicator();
  try {
    const response = await apiRequest(`/sessions/${sessionId}/messages`, {
      method: "POST",
      body: JSON.stringify({ message, file_ids: [...selectedFileIds] }),
    });
    workingIndicator.remove();
    appendMessage(
      "assistant",
      response.result.message,
      resultStatusLabel(response.result),
      "",
      true,
      response.result.rule_results || [],
    );
    renderTurnDetails(response.result);
    setStatus("Turn complete.");
  } catch (error) {
    workingIndicator.remove();
    if (await recoverFromMissingSession(error, message)) {
      return;
    }
    if (isMissingReport(error)) {
      const lost = attachedFiles.length === 1 ? attachedFiles[0].filename : "A selected file";
      const explanation = `${lost} is no longer available and was removed from this session.`;
      appendMessage("assistant", explanation, "request_error");
      setStatus(explanation, true);
    } else {
      appendMessage("assistant", error.message, "request_error");
      setStatus(error.message, true);
    }
    messageInput.value = message;
    if (attachedFiles.length > 0) {
      // Reloading the list also drops any selected file that is gone.
      await loadFiles().catch(() => {});
    }
  } finally {
    setBusy(false);
    messageInput.focus();
  }
}

function setCopyButtonState(label, stateClass = null) {
  copySessionIdButton.setAttribute("aria-label", label);
  copySessionIdButton.title = label;
  copySessionIdButton.classList.remove("copy-button-copied", "copy-button-failed");
  if (stateClass !== null) {
    copySessionIdButton.classList.add(stateClass);
  }
}

async function copySessionId() {
  if (sessionId === null) {
    return;
  }
  try {
    await navigator.clipboard.writeText(sessionId);
    setCopyButtonState("Session ID copied", "copy-button-copied");
  } catch (_error) {
    setCopyButtonState("Copy failed", "copy-button-failed");
  }
  setTimeout(() => setCopyButtonState("Copy session ID"), 2000);
}

function exportSession() {
  if (sessionId === null || requestInProgress || fileOperationInProgress) {
    return;
  }
  window.location.href = `${apiBase}/sessions/${encodeURIComponent(sessionId)}/export`;
}

function openInLangfuse() {
  const url = langfuseSessionUrl();
  if (url !== null) {
    window.open(url, "_blank", "noopener,noreferrer");
  }
}

form.addEventListener("submit", submitMessage);
newSessionButton.addEventListener("click", () => createSession());
copySessionIdButton.addEventListener("click", copySessionId);
function closeDemoMenu() {
  demoList.hidden = true;
  demoButton.setAttribute("aria-expanded", "false");
}

for (const demo of demos) {
  const item = document.createElement("li");
  item.setAttribute("role", "none");
  const choice = document.createElement("button");
  choice.type = "button";
  choice.className = "demo-choice";
  choice.setAttribute("role", "menuitem");
  choice.textContent = demo.title;
  choice.addEventListener("click", () => {
    closeDemoMenu();
    createSession(demo.session_id);
  });
  item.append(choice);
  demoList.append(item);
}

demoButton.addEventListener("click", () => {
  const opening = demoList.hidden;
  demoList.hidden = !opening;
  demoButton.setAttribute("aria-expanded", String(opening));
});
document.addEventListener("click", (event) => {
  if (!event.target.closest(".demo-menu")) {
    closeDemoMenu();
  }
});
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape") {
    closeDemoMenu();
  }
});
exportButton.addEventListener("click", exportSession);
langfuseButton.addEventListener("click", openInLangfuse);
uploadButton.addEventListener("click", () => reportUpload.click());
reportUpload.addEventListener("change", () => uploadFiles([...reportUpload.files]));
form.addEventListener("dragenter", (event) => {
  if (dragCarriesFiles(event)) {
    event.preventDefault();
    dragDepth += 1;
    if (uploadsAvailable()) {
      form.classList.add("drag-active");
    }
  }
});
form.addEventListener("dragover", (event) => {
  if (dragCarriesFiles(event)) {
    event.preventDefault();
    if (uploadsAvailable()) {
      form.classList.add("drag-active");
    }
  }
});
form.addEventListener("dragleave", (event) => {
  if (dragCarriesFiles(event)) {
    dragDepth = Math.max(0, dragDepth - 1);
    if (dragDepth === 0) {
      form.classList.remove("drag-active");
    }
  }
});
form.addEventListener("drop", (event) => {
  if (dragCarriesFiles(event)) {
    handleFileDrop(event);
  }
});
// Without these, dropping a file outside the composer makes the browser open it.
window.addEventListener("dragover", (event) => {
  if (dragCarriesFiles(event)) {
    event.preventDefault();
  }
});
window.addEventListener("drop", (event) => {
  if (dragCarriesFiles(event)) {
    event.preventDefault();
    clearDragActive();
  }
});
messageInput.addEventListener("input", updateControls);
messageInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    form.requestSubmit();
  }
});

if ("scrollRestoration" in window.history) {
  window.history.scrollRestoration = "manual";
}
window.addEventListener("pageshow", resetSessionScroll);
window.addEventListener("popstate", () => window.location.reload());
createSession(sessionIdFromPath(), window.location.pathname === "/");
