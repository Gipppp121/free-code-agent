<p align="center">
  <img src="assets/hero.png" alt="free-code-agent: your own $0/mo local AI coding agent" width="100%">
</p>

<p align="center">
  <b>Your own $0/mo local AI coding agent.</b><br>
  One command scans your GPU/RAM, picks the strongest coding model that fits, tunes a 16K to 128K context in Ollama, and wires it into Claude Code, Codex, Aider or OpenCode. Offline.
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-22c55e?style=flat-square" alt="MIT"></a>
  <img src="https://img.shields.io/badge/macOS%20%7C%20Linux%20%7C%20Windows-supported-0f172a?style=flat-square" alt="macOS | Linux | Windows">
  <img src="https://img.shields.io/badge/python-3.9%2B-3776ab?style=flat-square&logo=python&logoColor=white" alt="Python 3.9+">
  <img src="https://img.shields.io/badge/dependencies-0-111827?style=flat-square" alt="zero dependencies">
  <a href="https://x.com/gippp69"><img src="https://img.shields.io/badge/Follow-%40gippp69-000000?style=flat-square&logo=x&logoColor=white" alt="Follow @gippp69"></a>
</p>

---

## Why

Ollama runs models locally, but out of the box it gives you a small default context window, no idea which model your machine can actually hold, and no wiring into the agent you already use. Coding agents read whole files and long tool outputs, so a small window silently truncates them and the agent looks dumb.

`fca` fixes the three boring parts in one pass: **pick** the right model for your memory, **tune** the context window to what fits, **wire** it into your agent.

| | `fca` | Ollama alone | $200/mo cloud coding plans |
|---|---|---|---|
| Monthly cost | **$0** | $0 | up to $200 |
| Picks a model that fits your GPU/RAM | **yes, automatic** | you guess | n/a |
| Context window for coding | **16K to 128K, sized to free memory** | small default | large |
| Wired into Claude Code / Codex / Aider / OpenCode | **one command** | manual config | own tools only |
| Works offline, code never leaves your machine | **yes** | yes | no |
| Rate limits / usage caps | **none** | none | yes |
| Raw model strength | local open models | local open models | strongest frontier models |

Honest trade-off: local open models are not frontier cloud models. They are free, private, unlimited and good enough for a lot of daily coding.

## Install

**macOS / Linux**

```bash
curl -fsSL https://raw.githubusercontent.com/Gipppp121/free-code-agent/main/install.sh | bash
```

**Windows (PowerShell)**

```powershell
irm https://raw.githubusercontent.com/Gipppp121/free-code-agent/main/install.ps1 | iex
```

**Let your coding agent do it.** Paste this repo URL into Claude Code, Codex, Gemini CLI or Cursor and say *"set it up for me"*. It follows [`AGENTS.md`](AGENTS.md): `fca scan` → `fca setup` → `fca wire`.

**From source**

```bash
git clone https://github.com/Gipppp121/free-code-agent && cd free-code-agent
python3 fca.py --dry-run
```

The installers put a single file in `~/.free-code-agent` and link `fca` onto your PATH. No sudo, no pip, no dependencies.

## Quick start

```bash
fca scan            # what hardware do I have?
fca pick            # which model + context fits?
fca setup           # install Ollama, pull the model, create the tuned fca-coder
fca wire claude     # paste the output, run claude
fca doctor          # verify everything
```

## Commands

### `fca scan`

Detects OS, architecture, CPU, cores, RAM, free disk, NVIDIA (`nvidia-smi`), AMD (`rocm-smi`) or Apple Silicon unified memory (`sysctl hw.memsize`). Real output on a GPU-less Linux box:

```text
fca scan
┌──────────────┬────────────────────────────┐
│ OS           │ Linux 6.12.115+            │
│ Arch         │ x86_64                     │
│ CPU          │ Intel(R) Xeon(R) Processor │
│ Cores        │ 8                          │
│ RAM          │ 15.63 GB                   │
│ Free disk    │ 21.4 GB                    │
│ GPU          │ none detected              │
│ Accel        │ CPU only                   │
│ Model budget │ 9.38 GB                    │
└──────────────┴────────────────────────────┘
  No GPU found: models run on CPU (slower, still $0). Use --vram to simulate a GPU.
```

### `fca pick`

Matches your memory budget against the built-in catalog of 8 local coding models and gives each one the largest context step (8K, 16K, 32K, 64K, 128K) that still fits. Agents need tool calling, so by default only tool-capable models can win (`--any-model` lifts that). Simulate any machine with `--vram`, `--ram` and `--unified`:

```text
$ fca pick --vram 24
fca pick  budget 24 GB · gpu · KV cache q8_0
┌───┬───────────────────────┬───────────────────────┬─────────┬───────┬─────────┐
│   │ model                 │ params                │ weights │ tools │ max ctx │
├───┼───────────────────────┼───────────────────────┼─────────┼───────┼─────────┤
│ ★ │ qwen3-coder:30b       │ 30B MoE (3B active)   │ 19 GB   │ yes   │ 64K     │
│ ✓ │ devstral:24b          │ 24B                   │ 14 GB   │ yes   │ 64K     │
│ ✓ │ qwen2.5-coder:32b     │ 32B                   │ 20 GB   │ yes   │ 16K     │
│ ✓ │ qwen2.5-coder:14b     │ 14B                   │ 9 GB    │ yes   │ 32K     │
│ ✓ │ deepseek-coder-v2:16b │ 16B MoE (2.4B active) │ 8.9 GB  │ no    │ 64K     │
│ ✓ │ gemma3:12b            │ 12B                   │ 8.1 GB  │ no    │ 128K    │
│ ✓ │ qwen2.5-coder:7b      │ 7B                    │ 4.7 GB  │ yes   │ 32K     │
│ ✓ │ qwen2.5-coder:3b      │ 3B                    │ 1.9 GB  │ yes   │ 32K     │
└───┴───────────────────────┴───────────────────────┴─────────┴───────┴─────────┘

✓ pick: qwen3-coder:30b  Q4_K_M · 64K context (Ollama default is 4K) · ~23.0 GB of 24 GB
  best local agentic coder, MoE keeps it fast
  next: fca setup --dry-run
```

| Your memory | Pick | Context |
|---|---|---|
| 8 GB GPU | `qwen2.5-coder:7b` | 32K |
| 16 GB GPU | `qwen2.5-coder:14b` | 32K |
| 24 GB GPU | `qwen3-coder:30b` | 64K |
| 48 GB+ GPU | `qwen3-coder:30b` | 128K |
| 32 GB Mac (unified) | `qwen3-coder:30b` | 32K |
| 8 GB RAM, no GPU | `qwen2.5-coder:3b` | 32K |

### `fca setup`

Checks for Ollama (prints the official installer, or runs it with `--install-ollama`), pulls the model, writes a tuned Modelfile and creates `fca-coder`. `--dry-run` previews every command and changes nothing:

```text
$ fca setup --dry-run --vram 24
fca setup  qwen3-coder:30b · 64K ctx · budget 24 GB  [dry run: nothing is changed]

1. Ollama
  ! ollama not found, would install with:
  $ sh -c "curl -fsSL https://ollama.com/install.sh | sh"   (dry run)

2. Pull model
  $ ollama pull qwen3-coder:30b   (dry run)

3. Tuned Modelfile (fca-coder)
  | # Generated by free-code-agent (fca) v0.1.0 · https://github.com/Gipppp121/free-code-agent
  | # base: Qwen3-Coder 30B-A3B (30B MoE (3B active), Q4_K_M) · budget 24 GB gpu
  | FROM qwen3-coder:30b
  | PARAMETER num_ctx 65536
  | PARAMETER temperature 0.2
  | PARAMETER top_p 0.9
  | PARAMETER repeat_penalty 1.05
  $ ollama create fca-coder -f /home/box/.free-code-agent/Modelfile   (dry run)

4. Server tuning  (fits the bigger context in the same memory)
  set before 'ollama serve': OLLAMA_FLASH_ATTENTION=1  OLLAMA_KV_CACHE_TYPE=q8_0

✓ preview complete: fca-coder = qwen3-coder:30b @ 64K
  next: fca wire claude   (or codex | aider | opencode)
```

Override anything with `--model devstral:24b --ctx 32768`.

### `fca wire [claude|codex|aider|opencode|all]`

Prints ready-to-paste config pointing your agent at the local model. `--shell powershell` for Windows, `--host` for a GPU box on your network.

```bash
$ fca wire claude
# Claude Code -> local Ollama (Anthropic-compatible API, Ollama 0.14+)
export ANTHROPIC_BASE_URL="http://localhost:11434"
export ANTHROPIC_AUTH_TOKEN="ollama"
export ANTHROPIC_API_KEY=""
export ANTHROPIC_MODEL="fca-coder"
export ANTHROPIC_DEFAULT_HAIKU_MODEL="fca-coder"
export CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="1"
claude --model fca-coder
```

| Client | What `fca wire` prints |
|---|---|
| Claude Code | `ANTHROPIC_BASE_URL=http://localhost:11434`, `ANTHROPIC_AUTH_TOKEN=ollama`, `claude --model fca-coder` |
| Codex | `OPENAI_BASE_URL=http://localhost:11434/v1`, `OPENAI_API_KEY=ollama`, `codex --oss -m fca-coder` + `config.toml` provider |
| Aider | `OLLAMA_API_BASE`, `aider --model ollama_chat/fca-coder` |
| OpenCode | `opencode.json` with an OpenAI-compatible Ollama provider |

### `fca bench`

Streams a standard coding prompt to `http://localhost:11434/api/generate` and reports **time-to-first-token** and **tokens/second** measured on your machine. Clean error if Ollama is not running.

### `fca doctor`

Checks Python, the Ollama binary, the daemon, the `fca-coder` model and its context window:

```text
fca doctor
  ✓ Python 3.9+      3.13.5
  ✗ Ollama binary    not found: https://ollama.com/download
  ✗ Ollama daemon    not reachable at http://127.0.0.1:11434: run 'ollama serve'
  ✗ fca-coder model  skipped (daemon down)
  ✗ Context window   skipped (daemon down)
! fix the items above
```

## Hardware, honestly

- Memory estimates = model weights (Ollama default quant) + 1 GB runtime + KV cache for the chosen context. They are estimates, so `fca` stays a step under your limit.
- The default KV cache estimate assumes `OLLAMA_FLASH_ATTENTION=1` and `OLLAMA_KV_CACHE_TYPE=q8_0` on the Ollama server (`fca setup` tells you). Use `--kv f16` if you keep the defaults.
- NVIDIA/AMD: budget = VRAM. Apple Silicon: ~70% of unified memory. CPU only: ~60% of RAM, which works but is much slower.
- Speed depends on your hardware. This repo ships **no benchmark numbers**; run `fca bench` to get yours.
- Model downloads are 2 GB to 20 GB.

## Models in the catalog

`qwen3-coder:30b` · `devstral:24b` · `qwen2.5-coder:32b` · `qwen2.5-coder:14b` · `deepseek-coder-v2:16b` · `gemma3:12b` · `qwen2.5-coder:7b` · `qwen2.5-coder:3b`

All models belong to their respective authors and licenses; `fca` only pulls them through Ollama.

## Development

```bash
pip install pytest
pytest -v
```

## License

[MIT](LICENSE) © 2026 gip · built by [@gippp69](https://x.com/gippp69)
