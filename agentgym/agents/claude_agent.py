"""
ClaudeAgent — Claude acts as the policy inside the terminal environment.

Each step it sees the latest terminal observation (appended to the running
conversation) and replies with one shell command. The conversation history is
the agent's working memory across the episode.

Note for reproducibility: an LLM policy is inherently non-deterministic, so it
is never used in the determinism tests — those use the scripted agents. This
agent is for real rollouts and the live dashboard.
"""

from __future__ import annotations

import os

import anthropic

SYSTEM_PROMPT = """You are an autonomous agent operating inside a sandboxed Linux terminal.

You will be given a task. To solve it, issue ONE shell command per turn.
After each command you will see the terminal output, then decide the next command.

Rules:
- Respond with ONLY the shell command. No explanation, no markdown, no backticks.
- One command per response, nothing else.
- You cannot use sudo.
- The network is disabled — no curl, wget, or pip install.
- Keep going until the task is solved.

Example:
Task: Create a file called hello.txt containing the word hi
Your response: echo "hi" > hello.txt"""


BROWSER_SYSTEM_PROMPT = """You are an agent operating a simple web UI.

Each turn you see the page — a list of widgets, each with an id in [brackets] —
and a GOAL. Respond with ONE command and nothing else:
- type <id> <text>       (fill a text field)
- select <id> <option>   (choose a dropdown option)
- check <id>             (tick a checkbox)   /   uncheck <id>
- click <id>             (click a button)

Rules:
- Use the exact widget id shown in brackets.
- One command per response. No explanation, no markdown.
- Complete the GOAL, then click the submit/run button to finish.

Example:
[email] textfield "Email" value=""
GOAL: enter "x@y.com" in Email
Your response: type email x@y.com"""


def system_prompt_for(env_type: str) -> str:
    """Pick the instruction prompt matching the environment the agent is in."""
    return BROWSER_SYSTEM_PROMPT if env_type == "browser" else SYSTEM_PROMPT


class ClaudeAgent:
    def __init__(self, model: str | None = None, max_tokens: int = 256, system: str | None = None):
        # API key is read by the SDK from ANTHROPIC_API_KEY (loaded from .env by
        # agentgym.config.load_env at the entry points). Model can be overridden
        # via AGENTGYM_CLAUDE_MODEL. `system` selects the instruction prompt
        # (terminal vs browser); defaults to the terminal prompt.
        self.client = anthropic.Anthropic()
        self.model = model or os.environ.get("AGENTGYM_CLAUDE_MODEL", "claude-sonnet-4-6")
        self.system = system or SYSTEM_PROMPT
        self.max_tokens = max_tokens
        self.history: list[dict] = []

    def reset(self):
        self.history = []

    def act(self, observation: str) -> str:
        self.history.append({"role": "user", "content": observation})
        response = self.client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=self.system,
            messages=self.history,
        )
        # Defensive: the response may have an empty content list or lead with a
        # non-text block (e.g. stop_reason=max_tokens, or a thinking/tool block).
        # Fall back to a harmless no-op rather than crashing the rollout.
        command = ""
        for block in response.content:
            if getattr(block, "type", None) == "text":
                command = block.text.strip()
                break
        self.history.append({"role": "assistant", "content": command or "(no command)"})
        return command
