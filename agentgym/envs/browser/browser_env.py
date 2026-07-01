"""
BrowserEnv — a simulated computer-use / browser environment.

The agent operates a synthetic UI (text fields, checkboxes, dropdowns, buttons)
by issuing simple text commands, and completes a goal such as "select this task
and click Run" or "fill the form and submit". This is the same approach as the
MiniWoB++ / WebShop research benchmarks: a *simulated* page, not a real browser.

Why simulated (and not real Chrome via Playwright): it is deterministic, offline
and fast, so it fits the reproducibility story and trains at scale. A real
browser backend would implement the same hooks — only `_apply_action` and
`_observe` would talk to Playwright instead of an in-memory page.

It reuses the SAME Environment base, RewardEngine, logger, curriculum and
dashboard as the terminal and grid envs — adding it was ~6 hooks, which is the
"ship a new environment type in days" claim made concrete.

Actions (one per step, plain text):
    type <id> <text>      set a text field's value
    select <id> <option>  choose a dropdown option
    check <id> / uncheck <id>   toggle a checkbox
    click <id>            click a button (the goal's submit button ends the task)

Reward: the potential (dense progress) is the fraction of the goal's
preconditions currently satisfied, so the agent is rewarded for filling each
field/box correctly — then the success bonus lands when it clicks submit with
everything correct.
"""

from __future__ import annotations

import copy

from gymnasium import spaces

from agentgym.core.env import Environment
from agentgym.envs.factory import register_env


@register_env("browser")
class BrowserEnv(Environment):
    env_type = "browser"

    def __init__(self, task, *, logger=None):
        self._page_spec = task.params
        self.title = ""
        self.widgets: list[dict] = []
        self.goal: dict = {}
        self._submitted_this_step = False
        super().__init__(task, logger=logger)

    def _build_spaces(self):
        return (
            spaces.Text(min_length=0, max_length=8192),
            spaces.Text(min_length=1, max_length=512),
        )

    # ---- framework hooks ----
    def _setup(self, options: dict) -> None:
        self.title = self._page_spec.get("page_title", "Page")
        self.widgets = copy.deepcopy(self._page_spec.get("widgets", []))
        self.goal = self._page_spec.get("goal", {})
        self._submitted_this_step = False
        for w in self.widgets:
            w.setdefault("value", "")
            if w["type"] == "checkbox":
                w.setdefault("checked", False)

    def _widget(self, wid):
        return next((w for w in self.widgets if w.get("id") == wid), None)

    def _apply_action(self, action) -> dict:
        self._submitted_this_step = False
        parts = str(action).strip().split(maxsplit=2)
        if not parts:
            return {"note": "empty action"}
        cmd = parts[0].lower()
        wid = parts[1] if len(parts) > 1 else None
        arg = parts[2] if len(parts) > 2 else ""
        w = self._widget(wid) if wid else None
        note = "ok"

        if cmd == "type" and w and w["type"] == "textfield":
            w["value"] = arg
        elif cmd == "select" and w and w["type"] == "dropdown":
            if arg in w.get("options", []):
                w["value"] = arg
            else:
                note = f"'{arg}' is not an option for '{wid}'"
        elif cmd in ("check", "uncheck") and w and w["type"] == "checkbox":
            w["checked"] = cmd == "check"
        elif cmd == "click" and w and w["type"] == "button":
            if wid == self.goal.get("submit"):
                self._submitted_this_step = True
        else:
            note = "no-op (unrecognized command or widget)"
        return {"parsed": f"{cmd} {wid or ''}".strip(), "note": note}

    def _preconditions(self) -> dict[str, bool]:
        """Each goal requirement -> satisfied? (drives shaping + success)."""
        checks: dict[str, bool] = {}
        for wid, val in self.goal.get("fields", {}).items():
            w = self._widget(wid)
            checks[f"field_{wid}"] = bool(w) and w.get("value") == val
        for wid, val in self.goal.get("selected", {}).items():
            w = self._widget(wid)
            checks[f"select_{wid}"] = bool(w) and w.get("value") == val
        for wid in self.goal.get("checked", []):
            w = self._widget(wid)
            checks[f"checked_{wid}"] = bool(w) and w.get("checked", False)
        return checks

    def _evaluate_signals(self) -> dict[str, bool]:
        signals = self._preconditions()
        signals["submitted"] = self._submitted_this_step
        return signals

    def _potential(self) -> float:
        pc = self._preconditions()
        if not pc:
            return 0.0
        return sum(1 for v in pc.values() if v) / len(pc)

    def _goals_met(self) -> bool:
        # Solved only when the submit button is clicked WHILE every precondition
        # holds — clicking submit early does not count.
        pc = self._preconditions()
        return self._submitted_this_step and all(pc.values())

    def _observe(self, action_info: dict | None = None):
        lines = [f"PAGE: {self.title}"]
        for w in self.widgets:
            t = w["type"]
            if t == "textfield":
                state = f'value="{w.get("value", "")}"'
            elif t == "checkbox":
                state = f'checked={str(w.get("checked", False)).lower()}'
            elif t == "dropdown":
                state = f'selected="{w.get("value") or "(none)"}" options={w.get("options", [])}'
            else:
                state = ""
            lines.append(f'  [{w["id"]}] {t:9} "{w.get("label", "")}" {state}'.rstrip())
        lines.append(f"GOAL: {self.task.description.strip()}")
        note = (action_info or {}).get("note")
        if note and note != "ok":
            lines.append(f"(last action: {note})")
        lines.append("> ")
        return "\n".join(lines)
