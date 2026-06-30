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


class ClaudeAgent:
    def __init__(self, model: str | None = None, max_tokens: int = 256):
        # API key is read by the SDK from ANTHROPIC_API_KEY (loaded from .env by
        # agentgym.config.load_env at the entry points). Model can be overridden
        # via AGENTGYM_CLAUDE_MODEL.
        self.client = anthropic.Anthropic()
        self.model = model or os.environ.get("AGENTGYM_CLAUDE_MODEL", "claude-sonnet-4-6")
        self.max_tokens = max_tokens
        self.history: list[dict] = []

    def reset(self):
        self.history = []

    def act(self, observation: str) -> str:
        self.history.append({"role": "user", "content": observation})
        response = self.client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=SYSTEM_PROMPT,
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
