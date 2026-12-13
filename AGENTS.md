# AGENTS.md: set up free-code-agent for the user

You are a coding agent (Claude Code, Codex, Gemini CLI, Cursor, OpenCode, ...). The user pasted this repo and said
"set it up for me". Goal: a local coding model running in Ollama with a tuned context window, wired into their agent,
at $0/mo. Use only the commands below and show the user each step's output.

## Steps

1. **Install fca** (no sudo, stdlib Python 3.9+):
   - macOS / Linux: `curl -fsSL https://raw.githubusercontent.com/Gipppp121/free-code-agent/main/install.sh | bash`
   - Windows: `irm https://raw.githubusercontent.com/Gipppp121/free-code-agent/main/install.ps1 | iex`
   - Or from a clone: `python3 fca.py <command>`
2. **Scan hardware:** `fca scan`, then `fca pick`. Tell the user which model and context were picked and why.
3. **Preview, then set up:** `fca setup --dry-run`, show the plan, then `fca setup`.
   - If Ollama is missing, ask the user before running `fca setup --install-ollama` (it runs Ollama's official installer).
   - The model download is 2 to 20 GB. Mention the size before pulling on a metered connection.
4. **Wire the agent the user named** (default: the one you are running in):
   `fca wire claude` | `fca wire codex` | `fca wire aider` | `fca wire opencode`
   Print the snippet. Only write it into a shell profile or config file if the user says yes.
5. **Verify:** `fca doctor` must show every check passing. Optional: `fca bench` for real TTFT and tok/s.

## Rules

- Never invent benchmark numbers; only report what `fca bench` measured on this machine.
- Do not touch the user's cloud API keys; the snippets only set variables for the current shell.
- If nothing fits (`fca pick` exits 1), say so and suggest `qwen2.5-coder:3b` on CPU.
- To test other hardware without changing anything: `fca pick --vram 24` or `fca pick --ram 32 --unified`.
