"""Integration tests for the local browser client and static assets."""

import hashlib
import re
import shutil
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import cast
from uuid import uuid4

import pytest
from httpx2 import Client, Response
from starlette.testclient import TestClient

from agentic_eval_toyapp.app import create_app
from agentic_eval_toyapp.config import AppSettings
from agentic_eval_toyapp.models import AgentTurnResult, ConversationMessage
from agentic_eval_toyapp.reports import StoredReport


class _FrontendAgent:
    async def run(
        self,
        user_message: str,
        *,
        history: Sequence[ConversationMessage] = (),
        session_id: str | None = None,
        reports: Sequence[StoredReport] = (),
    ) -> AgentTurnResult:
        del session_id, reports
        raise AssertionError("frontend asset tests must not execute an agent turn")


def _build_client(*, app_name: str = "Frontend Test Target") -> Client:
    application = create_app(
        AppSettings(app_name=app_name, langfuse_enabled=False),
        agent=_FrontendAgent(),
    )
    return cast(Client, TestClient(application))


def test_root_page_loads_with_accessible_controls() -> None:
    """The browser shell should expose the intended accessible controls."""
    response: Response = _build_client().get("/")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "Frontend Test Target" in response.text
    assert 'id="chat-form"' in response.text
    assert 'id="new-session"' in response.text
    assert 'for="message-input"' in response.text
    assert 'role="log"' in response.text
    assert 'role="status"' in response.text
    assert 'id="execution-details"' in response.text
    assert (
        '<details id="execution-details" class="execution-details" open>'
        in response.text
    )
    assert "Execution details" in response.text
    assert "Ask about policies or upload a file" in response.text
    assert 'id="files-panel"' in response.text
    assert response.text.index('id="files-panel"') < response.text.index(
        '<form id="chat-form"'
    )
    assert 'id="report-upload"' in response.text
    assert 'id="upload-report-button"' in response.text
    assert 'id="uploaded-files"' in response.text
    assert 'id="upload-status"' in response.text
    assert 'id="execution-steps"' in response.text
    assert 'id="report-references"' not in response.text
    assert "Report references" not in response.text
    assert "Outcome reason" in response.text
    assert "Model calls" in response.text
    assert "Final model action" in response.text
    assert 'id="controller-events"' in response.text
    assert 'id="validation-findings"' in response.text
    assert 'id="model-actions"' in response.text
    assert "Provider calls" not in response.text
    assert "Enter sends." not in response.text
    assert 'data-api-base="/api/v1"' in response.text
    assert 'href="/static/style.css?v=' in response.text
    assert 'src="/static/vendor/markdown-it.umd.min.js"' in response.text
    assert 'src="/static/vendor/purify.min.js"' in response.text
    assert 'src="/static/app.js?v=' in response.text
    assert "://testserver/static/" not in response.text
    assert (
        response.text.index("/static/vendor/markdown-it.umd.min.js")
        < response.text.index("/static/vendor/purify.min.js")
        < response.text.index("/static/app.js")
    )
    assert '<div class="details-scroll">' in response.text


def test_uuid_session_path_loads_the_same_browser_shell() -> None:
    """A shareable session URL should bootstrap the existing browser client."""
    client = _build_client()
    root_response: Response = client.get("/")
    session_response: Response = client.get(f"/session/{uuid4()}")

    assert session_response.status_code == 200
    assert session_response.text == root_response.text
    assert (
        session_response.headers["content-security-policy"]
        == root_response.headers["content-security-policy"]
    )
    assert session_response.headers["x-content-type-options"] == "nosniff"


@pytest.mark.parametrize(
    "path",
    [
        "/not-a-session-id",
        "/session/not-a-session-id",
        "/00000000-0000-4000-8000-000000000000",
    ],
)
def test_unknown_browser_path_does_not_load_the_shell(path: str) -> None:
    """The named session route must not mask unknown application paths."""
    response: Response = _build_client().get(path)

    assert response.status_code == 404
    assert response.headers["content-type"].startswith("application/json")


def test_compact_file_panel_and_composer_upload_controls() -> None:
    """Upload stays separate from sending, with discoverable file instructions."""
    html: str = _build_client().get("/").text

    file_panel = html.split('<section id="files-panel"', 1)[1].split("</section>", 1)[0]
    composer = html.split('<form id="chat-form"', 1)[1].split("</form>", 1)[0]
    assert "Session file(s)" in file_panel
    assert 'id="file-help-tooltip"' in file_panel
    assert "Select a file and send a message to have it checked." in file_panel
    assert "Deselect a file to exclude it from your messages." in file_panel
    assert "You can select one file for one message." in file_panel
    assert "To choose a different file, deselect the selected one first." in file_panel
    tooltip_section = file_panel.split('id="file-help-tooltip"', 1)[1]
    help_tooltip = tooltip_section.split("</div>", 1)[0]
    assert help_tooltip.count("<li>") == 5
    assert "<br>" not in help_tooltip
    assert 'id="uploaded-files"' in file_panel
    assert 'id="report-upload"' not in file_panel
    assert 'aria-describedby="file-help-tooltip"' in file_panel
    assert composer.index('id="upload-report-button"') < composer.index(
        'id="send-message"'
    )
    assert 'id="upload-control" class="tooltip-anchor" hidden' in composer
    assert 'id="report-upload" type="file"' in composer
    upload_input = composer.split('id="report-upload"', 1)[1].split(">", 1)[0]
    assert upload_input.endswith(" hidden disabled")
    assert 'aria-describedby="upload-tooltip"' in composer
    assert (
        "Choose a text, Markdown, PDF or image file, such as an MC or a receipt"
        in composer
    )
    assert 'id="message-input"' in composer
    assert 'rows="2"' in composer


def test_upload_accepts_images_and_shows_warning() -> None:
    """Photos are accepted, and the page warns against uploading real documents."""
    html: str = _build_client().get("/").text
    composer = html.split('<form id="chat-form"', 1)[1].split("</form>", 1)[0]

    accept = composer.split('id="report-upload"', 1)[1].split('accept="', 1)[1]
    accept = accept.split('"', 1)[0]
    assert ".txt,.md,.pdf" in accept
    assert ".png,.jpg,.jpeg,.webp,.gif" in accept
    warning = composer.split('id="upload-warning"', 1)[1].split("</p>", 1)[0]
    assert (
        "This is a demo. Don't upload real medical certificates or receipts. "
        "Use the sample files or make up your own. "
        "Everything you upload is recorded in traces."
    ) in " ".join(warning.split())
    assert composer.index('id="upload-control"') < composer.index('id="upload-warning"')


def test_chat_page_links_sample_files() -> None:
    """The page lists a text and an image link for every synthetic sample."""
    html: str = _build_client().get("/").text
    sample_ids = [f"mc-0{n}" for n in range(1, 6)] + [
        f"receipt-0{n}" for n in range(1, 6)
    ]
    for sample_id in sample_ids:
        for extension in ("txt", "png"):
            assert f'href="/static/samples/{sample_id}.{extension}"' in html
    assert html.index('id="upload-control"') < html.index('id="sample-files"')


def test_root_page_escapes_configuration_and_sets_browser_guards() -> None:
    """Configuration text must not become executable markup."""
    response: Response = _build_client(
        app_name="Target <script>alert('unsafe')</script>"
    ).get("/")

    assert "<script>alert" not in response.text
    assert "&lt;script&gt;" in response.text
    assert "default-src 'self'" in response.headers["content-security-policy"]
    assert "frame-ancestors 'none'" in response.headers["content-security-policy"]
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["cache-control"] == "no-store"
    # Langfuse project URLs travel in data- attributes, so only loaded or linked
    # remote resources are forbidden.
    assert 'src="https://' not in response.text
    assert 'href="https://' not in response.text


def test_browser_assets_use_one_content_derived_cache_version() -> None:
    """The HTML shell must not reuse stale application JavaScript or CSS."""
    html: str = _build_client().get("/").text

    stylesheet_version = html.split("/static/style.css?v=", 1)[1].split('"', 1)[0]
    javascript_version = html.split("/static/app.js?v=", 1)[1].split('"', 1)[0]

    assert stylesheet_version == javascript_version
    assert len(javascript_version) == 12
    assert all(character in "0123456789abcdef" for character in javascript_version)


def test_javascript_uses_the_versioned_api_and_safe_dom_rendering() -> None:
    """The browser must use the shared API and avoid HTML injection sinks."""
    response: Response = _build_client().get("/static/app.js")

    assert response.status_code == 200
    assert "javascript" in response.headers["content-type"]
    assert 'apiRequest("/sessions"' in response.text
    assert "class ApiRequestError extends Error" in response.text
    assert "this.status = status" in response.text
    assert "function sessionIdFromPath()" in response.text
    assert "window.location.pathname.match(" in response.text
    assert "const path = `/session/${encodeURIComponent(id)}`" in response.text
    assert "function updateSessionUrl(id, replace = false)" in response.text
    assert 'const method = replace ? "replaceState" : "pushState"' in response.text
    assert "window.history[method]({ sessionId: id }" in response.text
    assert "apiRequest(`/sessions/${encodeURIComponent(resumeId)}`)" in response.text
    assert "error.status !== 404" in response.text
    assert "is no longer available. Started a new session instead." in response.text
    assert (
        'createSession(sessionIdFromPath(), window.location.pathname === "/")'
        in response.text
    )
    assert 'window.addEventListener("popstate", () => window.location.reload())' in (
        response.text
    )
    assert "/sessions/${sessionId}/messages" in response.text
    assert "textContent" in response.text
    assert "replaceChildren" in response.text
    assert "renderCitations" in response.text
    assert 'setAttribute("aria-controls"' in response.text
    assert 'window.matchMedia("(prefers-reduced-motion: reduce)")' in response.text
    assert "HTMLDetailsElement" in response.text
    assert "executionDetails.open = true" in response.text
    assert "!event.shiftKey && !event.isComposing" in response.text
    assert 'return "Needs clarification"' in response.text
    assert 'return "Answered"' in response.text
    assert "validation_findings" in response.text
    assert "controller_events" in response.text
    assert "model_actions" in response.text
    assert "formatModelAction" in response.text
    assert "new FormData()" in response.text
    assert 'body.append("file", file)' in response.text
    assert "body: JSON.stringify({ message, file_ids: [...selectedFileIds] })" in (
        response.text
    )
    assert "selectedFileIds.delete(file.file_id)" in response.text
    assert "selectedFileIds.add(file.file_id)" in response.text
    assert "selected for messages." not in response.text
    assert "deleted from this session." not in response.text
    assert 'method: "DELETE"' in response.text
    assert "apiRequest(`/sessions/${sessionId}/files`)" in response.text
    assert (
        'uploadButton.addEventListener("click", () => reportUpload.click())'
        in response.text
    )
    assert "fileOperationInProgress || filesPanel.hidden" in response.text
    assert "uploadControl.hidden = filesPanel.hidden" in response.text
    assert (
        'appendMessage(message.role, message.content, "", "", false)' in response.text
    )
    assert "function resetSessionScroll()" in response.text
    assert "transcript.scrollTop = 0" in response.text
    assert "detailsScroll.scrollTop = 0" in response.text
    assert "uploadedFiles.scrollTop = 0" in response.text
    assert 'window.scrollTo({ top: 0, left: 0, behavior: "instant" })' in response.text
    assert 'window.history.scrollRestoration = "manual"' in response.text
    assert 'window.addEventListener("pageshow", resetSessionScroll)' in response.text
    assert "sessionFiles.push(metadata);" in response.text
    assert "uploaded. Select it to use it in a message." not in response.text
    assert (
        'setStatus("Session ready. Send a message when you are ready.")'
        not in response.text
    )
    assert "result.execution_steps || []" in response.text
    assert "result.attachment_references || []" not in response.text
    assert "window.markdownit({ html: false" in response.text
    assert "window.DOMPurify.sanitize" in response.text
    assert "RETURN_DOM_FRAGMENT: true" in response.text
    assert "ALLOWED_TAGS: markdownTags" in response.text
    assert "container.append(fragment)" in response.text
    assert '"No retrieval was performed."' in response.text
    assert "catch (error)" in response.text
    assert "workingIndicator.remove()" in response.text
    assert "setBusy(false)" in response.text
    assert "messageInput.focus()" in response.text
    assert "Answered without evidence" not in response.text
    assert "event.ctrlKey" not in response.text
    assert "event.metaKey" not in response.text
    assert "innerHTML" not in response.text
    assert "eval(" not in response.text


def test_file_input_accepts_multiple_files() -> None:
    html: str = _build_client().get("/").text
    composer = html.split('<form id="chat-form"', 1)[1].split("</form>", 1)[0]
    file_input = composer.split('id="report-upload"', 1)[1].split(">", 1)[0]

    assert "multiple" in file_input


def test_composer_supports_drag_and_drop() -> None:
    client = _build_client()
    script = client.get("/static/app.js").text
    styles = client.get("/static/style.css").text

    for token in (
        'form.addEventListener("dragenter"',
        'form.addEventListener("dragover"',
        'form.addEventListener("dragleave"',
        'form.addEventListener("drop"',
        'window.addEventListener("dragover"',
        'window.addEventListener("drop"',
        'includes("Files")',
        "event.dataTransfer",
        "uploadFiles([...reportUpload.files])",
        "Wait for the reply to finish.",
    ):
        assert token in script, token
    assert "if (uploadsAvailable())" in script
    assert "drag-active" in styles
    assert "display: list-item" in styles


def test_upload_reports_progress_across_files() -> None:
    script = _build_client().get("/static/app.js").text

    assert '"Uploading and transcribing" : "Uploading"' in script
    assert "${index + 1} of ${files.length}: " in script


def test_javascript_recovers_from_a_removed_session_in_every_flow() -> None:
    """Send, upload, listing, and delete must restart a session that is gone."""
    script = _build_client().get("/static/app.js").text

    # Both request helpers expose the status and the API error code.
    assert "constructor(message, status, code = null)" in script
    assert "this.code = code" in script
    assert script.count("throw new ApiRequestError(") >= 2
    assert "payload.code ?? null" in script

    assert "function isMissingSession(error)" in script
    assert 'error.code === "session_not_found"' in script
    assert 'async function recoverFromMissingSession(error, draft = "")' in script
    assert "has expired or was removed to free space" in script
    for flow in ("loadFiles", "uploadFiles", "deleteFile", "submitMessage"):
        body = script.split(f"async function {flow}(", 1)[1].split(
            "\nasync function ", 1
        )[0]
        assert "recoverFromMissingSession(" in body, flow
    # The unsent message is carried into the replacement session.
    assert "recoverFromMissingSession(error, message)" in script
    assert "messageInput.value = draft" in script
    # createSession keeps the recovery notice instead of clearing it.
    assert (
        'async function createSession(resumeId = null, replaceUrl = false, notice = "")'
        in script
    )


def test_javascript_explains_an_attachment_that_is_no_longer_available() -> None:
    script = _build_client().get("/static/app.js").text

    assert 'error.code === "attachment_not_found"' in script
    assert "is no longer available and was removed from this session" in script


def test_stylesheet_is_local_and_contains_responsive_layout() -> None:
    """The demo UI should not depend on a CDN or fixed desktop viewport."""
    response: Response = _build_client().get("/static/style.css")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/css")
    assert "@media (max-width: 900px)" in response.text
    assert "@media (max-width: 560px)" in response.text
    assert "@media (prefers-reduced-motion: reduce)" in response.text
    assert "@media (prefers-reduced-transparency: reduce)" in response.text
    assert "@media (prefers-contrast: more)" in response.text
    assert "backdrop-filter" in response.text
    assert ".files-panel[hidden]" in response.text
    assert ".uploaded-files" in response.text
    assert "max-height: 7rem" in response.text
    assert ".tooltip-anchor:focus-within .tooltip-bubble" in response.text
    assert ".tooltip-anchor[hidden]" in response.text
    assert ".upload-button" in response.text
    assert ".uploaded-file.is-selected" in response.text
    assert ".message-user .message-body p" in response.text
    assert "white-space: pre-wrap" in response.text
    assert "height: 100dvh" in response.text
    assert "grid-template-rows: minmax(0, 1fr)" in response.text
    assert ".details-scroll" in response.text
    assert "scrollbar-width: thin" in response.text
    assert ".message-body blockquote" in response.text
    assert ".message-body pre" in response.text
    assert "http://" not in response.text
    assert "https://" not in response.text


@pytest.mark.parametrize(
    ("filename", "sha256"),
    [
        (
            "markdown-it.umd.min.js",
            "391f2aa638e75e6c7859d0a5c5650ef0956722a45998f17e05b83bc655778e1e",
        ),
        (
            "purify.min.js",
            "cd37898f9782adf54820c413191b5691803f0f137c799d6edcfd38523b4c2c31",
        ),
    ],
)
def test_pinned_markdown_assets_are_served_locally(filename: str, sha256: str) -> None:
    """Offline browser bundles should be byte-identical to reviewed releases."""
    response: Response = _build_client().get(f"/static/vendor/{filename}")

    assert response.status_code == 200
    assert "javascript" in response.headers["content-type"]
    assert hashlib.sha256(response.content).hexdigest() == sha256


@pytest.mark.skipif(shutil.which("node") is None, reason="Node is not installed")
def test_pinned_markdown_renderer_formats_text_without_raw_html() -> None:
    """The shipped parser must format emphasis while escaping untrusted HTML."""
    bundle = (
        Path(__file__).parents[2]
        / "src/agentic_eval_toyapp/static/vendor/markdown-it.umd.min.js"
    )
    script = """
const MarkdownIt = require(process.argv[1]);
const markdown = MarkdownIt({ html: false, linkify: true, breaks: false });
process.stdout.write(markdown.render('**Bold**\\n\\n- item\\n\\n<script>alert(1)</script>\\n\\n[bad](javascript:alert(1))'));
"""

    output = subprocess.run(
        ["node", "-e", script, str(bundle)],
        check=True,
        capture_output=True,
        text=True,
        timeout=5,
    ).stdout

    assert "<strong>Bold</strong>" in output
    assert "<li>item</li>" in output
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in output
    assert "<script>" not in output
    assert 'href="javascript:' not in output


def _build_client_with_project_url(project_url: str | None) -> Client:
    application = create_app(
        AppSettings(app_name="Frontend Test Target", langfuse_project_url=project_url),
        agent=_FrontendAgent(),
    )
    return cast(Client, TestClient(application))


def test_langfuse_button_is_hidden_by_default_and_wired_to_both_urls() -> None:
    """The shell ships the button hidden and carries the default and demo URLs."""
    html = _build_client_with_project_url(None).get("/").text

    assert 'id="langfuse-session"' in html
    assert 'data-langfuse-project-url=""' in html
    assert "data-demos=" in html
    assert "gcapdev.aip.gov.sg/langfuse/project/cmvp7ubyb0001021vboemw2i3" in html


def test_configured_project_url_reaches_the_browser_shell() -> None:
    html = (
        _build_client_with_project_url("https://langfuse.example/project/abc/")
        .get("/")
        .text
    )

    assert 'data-langfuse-project-url="https://langfuse.example/project/abc"' in html


def test_javascript_builds_the_langfuse_session_link_safely() -> None:
    js = _build_client().get("/static/app.js").text

    assert "demo.langfuse_project_url" in js
    assert "/sessions/${encodeURIComponent(sessionId)}" in js
    assert "langfuseButton.hidden = langfuseSessionUrl() === null" in js
    assert 'window.open(url, "_blank", "noopener,noreferrer")' in js


def test_header_links_to_policies() -> None:
    """The chat page header links to the read-only Policies page."""
    response: Response = _build_client().get("/")

    assert '<a class="header-link" href="/policies">' in response.text


def test_body_exposes_max_files_per_message() -> None:
    """The browser reads the selection limit from the page, not a constant."""
    body = _build_client().get("/").text.split("<body", 1)[1].split(">", 1)[0]

    assert 'data-max-files-per-message="1"' in body


def test_other_files_are_locked_once_the_limit_is_reached() -> None:
    """Other files can't be selected until the selected one is deselected."""
    script = _build_client().get("/static/app.js").text

    assert "!isSelected && selectedFileIds.size >= maxFilesPerMessage" in script
    assert "select.disabled = true;" in script
    assert '" is-locked"' in script
    assert "Deselect the selected file first." in script
    assert "You can select up to" not in script


def test_chat_page_describes_three_flows() -> None:
    """The page tells one story: policy Q&A, MC review and expense review."""
    text = _build_client(app_name="Northstar HR Assistant").get("/").text

    assert "policy" in text
    assert "medical certificate" in text
    assert "expense" in text
    assert "Report Assistant" not in text


def test_locator_labels_for_whole_files_and_transcriptions_are_plain() -> None:
    """Rule cards say "whole file" and "transcription", not "section ..."."""
    script = _build_client().get("/static/app.js").text

    assert 'locator.section === "Document"' in script
    assert 'return "whole file";' in script
    assert 'locator.section === "Transcription"' in script
    assert 'return "transcription";' in script


def test_unmatched_citation_link_says_the_passage_was_not_retrieved() -> None:
    """A citation outside the retrieved sources explains that to screen readers."""
    script = _build_client().get("/static/app.js").text

    assert "This passage was not among the retrieved sources." in script


def test_upload_tooltip_describes_one_file_per_message() -> None:
    """The help text allows several uploads but one file per message."""
    html = _build_client().get("/").text

    assert "You can upload several files, but a message uses one." in html
    assert "Select files and send" not in html


def test_app_js_has_no_analysis_names() -> None:
    script = _build_client().get("/static/app.js").text

    assert "route_analysis" not in script
    assert "report_references" not in script
    assert "Toy app" not in script
    assert "No report references" not in script


def test_app_js_selects_one_file_and_renders_rule_results() -> None:
    """The script keeps one selected file per message and renders rule cards."""
    script = _build_client().get("/static/app.js").text

    assert "const selectedFileIds = new Set()" in script
    assert "document.body.dataset.maxFilesPerMessage" in script
    assert "file_ids: [...selectedFileIds]" in script
    assert "function renderRuleResults(ruleResults)" in script
    assert "result.rule_results || []" in script
    for label in (
        '"Meets this rule"',
        '"Doesn\'t meet this rule"',
        '"Can\'t tell from the attachment"',
    ):
        assert label in script
    assert 'capabilities.actions.includes("route_mc_review")' in script
    assert "innerHTML" not in script


def test_route_cards_are_inside_how_it_works() -> None:
    """The route cards live in the closed menu while the safety note stays visible."""
    html: str = _build_client().get("/").text

    details_start = html.index('<details class="intro-details">')
    details_end = html.index("</details>", details_start)
    intro = html[details_start:details_end]

    assert '<details class="intro-details">' in html
    assert re.search(r"<details class=\"intro-details\"[^>]*\sopen", html) is None
    assert '<ul class="route-cards" aria-label="What you can ask">' in intro
    assert intro.index("<summary>How it works</summary>") < intro.index("route-cards")
    assert 'class="route-note"' not in intro
    assert 'class="route-note"' in html
    assert html.index('class="route-note"') < details_start
    assert html.index("<h1>") < html.index('class="route-note"')


def test_drop_hint_follows_the_upload_controls() -> None:
    client = _build_client()
    html: str = client.get("/").text
    script = client.get("/static/app.js").text

    assert 'id="drop-hint"' in html
    assert "dropHint.hidden = uploadUnavailable;" in script


def test_how_it_works_shows_a_flow_diagram_of_the_three_routes() -> None:
    """The diagram names the coordinator and the three routes, without inline styles."""
    html: str = _build_client().get("/").text

    intro = html.split('<details class="intro-details">', 1)[1].split("</details>", 1)[
        0
    ]
    diagram = intro.split('<figure class="flow-diagram"', 1)[1].split("</figure>", 1)[0]
    assert "Coordinator" in diagram
    routes = diagram.split('<ul class="flow-routes">', 1)[1].split("</ul>", 1)[0]
    assert routes.count('<li class="flow-node flow-route">') == 3
    for name in ("Policy Q&amp;A", "MC review", "Expense review"):
        assert name in routes
    assert "style=" not in diagram
