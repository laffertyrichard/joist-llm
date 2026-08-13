from __future__ import annotations

import json
import os
import shutil
import subprocess
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

pytestmark = pytest.mark.browser

_AGENT_HTML = Path(__file__).resolve().parents[2] / "src/joist_llm/static/agent.html"
_FIXTURE_SCRIPT = r"""(() => {
  window.__decision = null;
  window.decide = kind => { window.__decision = kind; };
  const actions = Array.from({length: 8}, (_, index) => ({
    action_type: 'modify_file', target: `src/example_${index}.py`,
    reason: 'Required by the approved UAT behavior and deliberately verbose to exercise wrapping.',
    expected_change: 'Implement the exact bounded behavior while preserving authorization boundaries.',
    allow_preexisting_user_change: false
  }));
  renderSession({
    workflow: 'coding', id: 'coding-session-browser-regression',
    workspace_root: '/tmp/browser-regression', request: 'Exercise a long approval plan.',
    active_model_id: 'mlx-community/Qwen3.6-35B-A3B-4bit', state: 'AWAITING_APPROVAL',
    events: [
      {type:'session_started', checkpoint:null, summary:'Coding session started', detail:{}},
      {type:'checkpoint_completed', checkpoint:'Inspect', summary:'Inspection complete', detail:{}},
      {type:'checkpoint_completed', checkpoint:'Plan', summary:'Coding plan ready', detail:{}},
      {type:'approval_requested', checkpoint:'Approval', summary:'Approval required before editing', detail:{}}
    ],
    plan: {
      id:'plan-browser', manifest_digest:'1234567890abcdef',
      summary:'A deliberately long implementation plan used to verify scrolling and approval-control access.',
      intended_behavior: Array.from({length:8},(_,i)=>`Required behavior ${i+1} remains bounded and independently reviewable.`),
      actions,
      validation: Array.from({length:5},(_,i)=>({name:`Validation ${i+1}`,command:['python','-m','pytest','-q',`tests/test_${i}.py`],purpose:'Verify the requested behavior without expanding scope.'})),
      proposed_diff:'--- a/src/example.py\n+++ b/src/example.py\n@@ -1 +1 @@\n-old\n+new'
    }, command_results:[]
  });
  return current.state;
})()"""


def _run_browser(session: str, *arguments: str) -> str:
    command = ["npx", "--no-install", "agent-browser", "--session", session, *arguments]
    result = subprocess.run(command, text=True, capture_output=True, timeout=60, check=False)
    if result.returncode:
        raise AssertionError(
            f"agent-browser failed ({result.returncode}): {' '.join(command)}\n"
            f"stdout: {result.stdout}\nstderr: {result.stderr}"
        )
    return result.stdout.strip()


def _evaluate(session: str, script: str):
    return json.loads(_run_browser(session, "eval", script))


@pytest.fixture(scope="module")
def workspace_url():
    if os.getenv("JOIST_BROWSER_TESTS") != "1":
        pytest.skip("set JOIST_BROWSER_TESTS=1 to run browser regressions")
    if shutil.which("npx") is None:
        pytest.fail("npx is required when JOIST_BROWSER_TESTS=1")
    prerequisite = subprocess.run(
        ["npx", "--no-install", "agent-browser", "--version"],
        text=True,
        capture_output=True,
        check=False,
    )
    if prerequisite.returncode:
        pytest.fail("install agent-browser before running with JOIST_BROWSER_TESTS=1")
    handler = partial(SimpleHTTPRequestHandler, directory=str(_AGENT_HTML.parent))
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/agent.html"
    finally:
        server.shutdown()
        thread.join(timeout=5)
        server.server_close()


@pytest.mark.parametrize(
    ("width", "height", "profile"),
    (
        (1440, 900, "large-desktop"),
        (1280, 720, "desktop"),
        (1024, 768, "compact-desktop"),
        # Browser zoom to 200% halves the effective CSS viewport dimensions.
        (640, 360, "1280-by-720-desktop-at-200-percent-zoom"),
    ),
)
def test_approval_controls_are_scrollable_pointer_and_keyboard_reachable(
    workspace_url: str, width: int, height: int, profile: str
) -> None:
    session = f"joist-approval-{width}-{height}"
    try:
        _run_browser(session, "open", workspace_url)
        _run_browser(session, "set", "viewport", str(width), str(height))
        _evaluate(session, _FIXTURE_SCRIPT)

        layout = _evaluate(
            session,
            """(() => {
              const conversation=document.querySelector('#conversation');
              const controls=Array.from(document.querySelectorAll('.actions button'));
              conversation.style.scrollBehavior='auto';
              conversation.scrollTop=0;
              const before=conversation.scrollTop;
              conversation.scrollTop=conversation.scrollHeight;
              const viewport=conversation.getBoundingClientRect();
              return {
                profile: __PROFILE__,
                clientHeight: conversation.clientHeight,
                scrollHeight: conversation.scrollHeight,
                overflowY: getComputedStyle(conversation).overflowY,
                mainHeight: document.querySelector('.main').getBoundingClientRect().height,
                shellHeight: document.querySelector('.shell').getBoundingClientRect().height,
                before,
                after: conversation.scrollTop,
                noHorizontalOverflow: document.documentElement.scrollWidth <= document.documentElement.clientWidth,
                controls: controls.map(button => {
                  const rect=button.getBoundingClientRect();
                  const hit=document.elementFromPoint(rect.left + rect.width / 2, rect.top + rect.height / 2);
                  return {
                    text: button.textContent.trim(),
                    top: rect.top,
                    bottom: rect.bottom,
                    visible: rect.top >= viewport.top && rect.bottom <= viewport.bottom,
                    pointerHit: hit === button || hit?.closest('button') === button
                  };
                })
              };
            })()""".replace("__PROFILE__", json.dumps(profile)),
        )
        assert layout["mainHeight"] <= layout["shellHeight"], layout
        assert layout["overflowY"] in {"auto", "scroll"}, layout
        assert layout["scrollHeight"] > layout["clientHeight"], layout
        assert layout["after"] > layout["before"], layout
        assert [item["text"] for item in layout["controls"]] == [
            "Review Details",
            "Approve & Execute",
            "Reject",
        ]
        assert layout["noHorizontalOverflow"] is True, layout
        assert all(item["visible"] and item["pointerHit"] for item in layout["controls"]), layout

        _run_browser(session, "click", ".actions button:first-child")
        assert _evaluate(session, "document.querySelector('.plan-details').open") is True

        _evaluate(session, _FIXTURE_SCRIPT)
        assert (
            _evaluate(session, "document.activeElement.textContent.trim()")
            == "Implementation Plan"
        )
        for expected in (
            "Review exact targets, evidence, and validation",
            "Review proposed patch",
            "Review Details",
            "Approve & Execute",
            "Reject",
        ):
            _run_browser(session, "press", "Tab")
            focused = _evaluate(
                session,
                """(() => {
                  const element=document.activeElement;
                  const rect=element.getBoundingClientRect();
                  const viewport=document.querySelector('#conversation').getBoundingClientRect();
                  return {
                    text: element.textContent.trim(),
                    visible: rect.top >= viewport.top && rect.bottom <= viewport.bottom,
                    outlineWidth: getComputedStyle(element).outlineWidth
                  };
                })()""",
            )
            assert focused["text"] == expected
            assert focused["visible"] is True
            if expected in {"Review Details", "Approve & Execute", "Reject"}:
                assert float(focused["outlineWidth"].removesuffix("px")) >= 2
        _run_browser(session, "press", "Enter")
        assert _evaluate(session, "window.__decision") == "reject"
    finally:
        _run_browser(session, "close")
