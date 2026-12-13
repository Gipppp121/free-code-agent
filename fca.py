#!/usr/bin/env python3
"""free-code-agent (fca): your own $0/mo local AI coding agent.

One command scans your GPU/RAM, picks the strongest local coding model that
actually fits, tunes the Ollama context window (16K-128K instead of the small
default), and wires it into Claude Code, Codex, Aider or OpenCode offline.

Zero dependencies: Python 3.9+ standard library only.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

__version__ = "0.1.0"

MODEL_ALIAS = "fca-coder"
LOCAL_URL = "http://localhost:11434"
OVERHEAD_GB = 1.0  # runtime + compute buffers on top of weights and KV cache
CTX_STEPS = [131072, 65536, 32768, 16384, 8192]
MIN_AGENT_CTX = 16384  # coding agents need room for files + tool output
KV_FACTOR = {"f16": 1.0, "q8_0": 0.5, "q4_0": 0.25}
CODING_TEMPERATURE = 0.2
REPO_URL = "https://github.com/Gipppp121/free-code-agent"


# --------------------------------------------------------------------------- #
# Model catalog
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Model:
    tag: str
    name: str
    params: str
    size_gb: float          # Ollama download size of the default quant ~= weight memory
    quant: str
    max_ctx: int            # native context length
    tools: bool             # tool calling supported in Ollama (needed by agents)
    kv_gb_per_1k: float     # f16 KV cache per 1K tokens (layers * kv_heads * head_dim * 2 * 2B)
    note: str


# Ordered strongest first for agentic coding. Sizes are the Ollama library
# defaults; KV numbers come from each model's published architecture.
CATALOG: List[Model] = [
    Model("qwen3-coder:30b", "Qwen3-Coder 30B-A3B", "30B MoE (3B active)", 19.0, "Q4_K_M", 262144, True, 0.094,
          "best local agentic coder, MoE keeps it fast"),
    Model("devstral:24b", "Devstral 24B", "24B", 14.0, "Q4_K_M", 131072, True, 0.160,
          "Mistral x All Hands agentic SWE model"),
    Model("qwen2.5-coder:32b", "Qwen2.5-Coder 32B", "32B", 20.0, "Q4_K_M", 32768, True, 0.250,
          "dense 32B, very strong code edits"),
    Model("qwen2.5-coder:14b", "Qwen2.5-Coder 14B", "14B", 9.0, "Q4_K_M", 32768, True, 0.188,
          "sweet spot for 12-16 GB cards"),
    Model("deepseek-coder-v2:16b", "DeepSeek-Coder-V2 Lite", "16B MoE (2.4B active)", 8.9, "Q4_0", 163840, False, 0.264,
          "fast completions, no tool calling"),
    Model("gemma3:12b", "Gemma 3 12B", "12B", 8.1, "Q4_K_M", 131072, False, 0.188,
          "solid generalist, no tool calling in Ollama"),
    Model("qwen2.5-coder:7b", "Qwen2.5-Coder 7B", "7B", 4.7, "Q4_K_M", 32768, True, 0.055,
          "runs on 8 GB GPUs and most laptops"),
    Model("qwen2.5-coder:3b", "Qwen2.5-Coder 3B", "3B", 1.9, "Q4_K_M", 32768, True, 0.035,
          "CPU-only and low-RAM fallback"),
]


def find_model(tag: str) -> Optional[Model]:
    for m in CATALOG:
        if m.tag == tag:
            return m
    return None


def required_gb(model: Model, ctx: int, kv: str = "q8_0") -> float:
    """Estimated memory to run model at ctx tokens with the given KV cache type."""
    kv_gb = model.kv_gb_per_1k * (ctx / 1024.0) * KV_FACTOR[kv]
    return round(model.size_gb + OVERHEAD_GB + kv_gb, 2)


def best_ctx(model: Model, budget_gb: float, kv: str = "q8_0", min_ctx: int = 8192) -> Optional[int]:
    """Largest context step (<= native max) that fits in the memory budget."""
    for ctx in CTX_STEPS:
        if ctx < min_ctx or ctx > model.max_ctx:
            continue
        if required_gb(model, ctx, kv) <= budget_gb:
            return ctx
    return None


def fmt_ctx(ctx: Optional[int]) -> str:
    return "-" if not ctx else f"{ctx // 1024}K"


# --------------------------------------------------------------------------- #
# Hardware detection
# --------------------------------------------------------------------------- #
@dataclass
class GPU:
    name: str
    vram_gb: float
    vendor: str


@dataclass
class Hardware:
    os: str
    arch: str
    cpu: str
    cores: int
    ram_gb: float
    disk_free_gb: float
    gpus: List[GPU] = field(default_factory=list)
    unified: bool = False      # Apple Silicon unified memory
    overridden: bool = False

    @property
    def vram_gb(self) -> float:
        return round(sum(g.vram_gb for g in self.gpus), 2)


Runner = Callable[[List[str]], Optional[str]]


def run_cmd(cmd: List[str], timeout: float = 6.0) -> Optional[str]:
    """Run a command and return stdout, or None if missing / failing."""
    if not shutil.which(cmd[0]):
        return None
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout if out.returncode == 0 else None


def parse_nvidia_smi(text: str) -> List[GPU]:
    """Parse 'nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits'."""
    gpus = []
    for line in (text or "").strip().splitlines():
        parts = [p.strip() for p in line.rsplit(",", 1)]
        if len(parts) != 2:
            continue
        try:
            mib = float(parts[1].split()[0])
        except (ValueError, IndexError):
            continue
        gpus.append(GPU(parts[0], round(mib / 1024.0, 2), "nvidia"))
    return gpus


def parse_rocm_smi(text: str) -> List[GPU]:
    """Parse 'rocm-smi --showmeminfo vram --csv' (bytes)."""
    gpus = []
    lines = [l for l in (text or "").strip().splitlines() if l.strip()]
    if not lines:
        return gpus
    header = [h.strip().lower() for h in lines[0].split(",")]
    try:
        col = next(i for i, h in enumerate(header) if "total memory" in h and "used" not in h)
    except StopIteration:
        return gpus
    for line in lines[1:]:
        cells = [c.strip() for c in line.split(",")]
        if len(cells) <= col:
            continue
        try:
            total = float(cells[col])
        except ValueError:
            continue
        gpus.append(GPU(f"AMD GPU ({cells[0]})", round(total / 1024 ** 3, 2), "amd"))
    return gpus


def parse_meminfo(text: str) -> float:
    m = re.search(r"^MemTotal:\s+(\d+)\s*kB", text or "", re.M)
    return round(int(m.group(1)) / 1024 ** 2, 2) if m else 0.0


def parse_memsize(text: str) -> float:
    try:
        return round(int((text or "").strip()) / 1024 ** 3, 2)
    except ValueError:
        return 0.0


def _windows_ram_gb() -> float:
    try:
        import ctypes

        class MEMSTAT(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

        st = MEMSTAT()
        st.dwLength = ctypes.sizeof(MEMSTAT)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))  # type: ignore[attr-defined]
        return round(st.ullTotalPhys / 1024 ** 3, 2)
    except Exception:
        return 0.0


def _cpu_name(system: str, runner: Runner) -> str:
    if system == "Darwin":
        out = runner(["sysctl", "-n", "machdep.cpu.brand_string"])
        if out and out.strip():
            return out.strip()
    if system == "Linux":
        try:
            text = Path("/proc/cpuinfo").read_text(errors="ignore")
            m = re.search(r"^(model name|Model)\s*:\s*(.+)$", text, re.M)
            if m:
                return m.group(2).strip()
        except OSError:
            pass
    return platform.processor() or platform.machine() or "unknown"


def detect_hardware(runner: Runner = run_cmd) -> Hardware:
    system = platform.system()
    arch = platform.machine().lower() or "unknown"
    ram = 0.0
    if system == "Linux":
        try:
            ram = parse_meminfo(Path("/proc/meminfo").read_text())
        except OSError:
            ram = 0.0
    elif system == "Darwin":
        ram = parse_memsize(runner(["sysctl", "-n", "hw.memsize"]) or "")
    elif system == "Windows":
        ram = _windows_ram_gb()

    try:
        disk = round(shutil.disk_usage(str(Path.home())).free / 1024 ** 3, 1)
    except OSError:
        disk = 0.0

    gpus: List[GPU] = []
    unified = system == "Darwin" and arch in ("arm64", "aarch64")
    if not unified:
        gpus = parse_nvidia_smi(runner(["nvidia-smi", "--query-gpu=name,memory.total",
                                        "--format=csv,noheader,nounits"]) or "")
        if not gpus:
            gpus = parse_rocm_smi(runner(["rocm-smi", "--showmeminfo", "vram", "--csv"]) or "")

    os_name = {"Darwin": "macOS", "Linux": "Linux", "Windows": "Windows"}.get(system, system or "unknown")
    release = platform.mac_ver()[0] if system == "Darwin" else platform.release()
    return Hardware(
        os=f"{os_name} {release}".strip(),
        arch=arch,
        cpu=_cpu_name(system, runner),
        cores=os.cpu_count() or 1,
        ram_gb=ram,
        disk_free_gb=disk,
        gpus=gpus,
        unified=unified,
    )


def apply_overrides(hw: Hardware, vram: Optional[float], ram: Optional[float],
                    unified: bool = False) -> Hardware:
    """Simulate any hardware profile: --vram 24, --ram 64 (--unified for Apple Silicon)."""
    if vram is None and ram is None and not unified:
        return hw
    hw.overridden = True
    if ram is not None:
        hw.ram_gb = float(ram)
    if unified:
        hw.unified, hw.gpus = True, []
        if vram is not None:
            hw.ram_gb = float(vram)
    elif vram is not None:
        hw.unified = False
        hw.gpus = [GPU(f"simulated GPU ({vram:g} GB)", float(vram), "override")] if vram > 0 else []
    elif ram is not None:
        hw.gpus = []  # --ram alone means CPU-only profile
    return hw


def memory_budget(hw: Hardware) -> Tuple[float, str]:
    """Memory the model may use, and the acceleration mode."""
    if hw.gpus and hw.vram_gb > 0:
        return round(hw.vram_gb, 2), "gpu"
    if hw.unified:
        return round(hw.ram_gb * 0.70, 2), "unified"   # macOS lets the GPU wire ~70% of RAM
    return round(hw.ram_gb * 0.60, 2), "cpu"           # leave room for OS, editor, browser


# --------------------------------------------------------------------------- #
# Model selection
# --------------------------------------------------------------------------- #
@dataclass
class Pick:
    model: Optional[Model]
    ctx: Optional[int]
    budget_gb: float
    mode: str
    kv: str
    table: List[Tuple[Model, Optional[int]]]

    @property
    def need_gb(self) -> float:
        return required_gb(self.model, self.ctx, self.kv) if self.model and self.ctx else 0.0


def pick_model(hw: Hardware, kv: str = "q8_0", require_tools: bool = True) -> Pick:
    budget, mode = memory_budget(hw)
    pool = [m for m in CATALOG if m.tools or not require_tools]
    table = [(m, best_ctx(m, budget, kv)) for m in CATALOG]
    for min_ctx in (MIN_AGENT_CTX, 8192):  # prefer >=16K; 8K only as last resort
        for m in pool:
            ctx = best_ctx(m, budget, kv, min_ctx)
            if ctx:
                return Pick(m, ctx, budget, mode, kv, table)
    return Pick(None, None, budget, mode, kv, table)


# --------------------------------------------------------------------------- #
# Output helpers
# --------------------------------------------------------------------------- #
class Style:
    on = False

    @classmethod
    def c(cls, code: str, s: str) -> str:
        return f"\033[{code}m{s}\033[0m" if cls.on else s


def bold(s: str) -> str: return Style.c("1", s)
def green(s: str) -> str: return Style.c("32", s)
def dim(s: str) -> str: return Style.c("2", s)
def yellow(s: str) -> str: return Style.c("33", s)
def red(s: str) -> str: return Style.c("31", s)
def cyan(s: str) -> str: return Style.c("36", s)


OK, BAD, WARN = "✓", "✗", "!"


def table(rows: List[List[str]], header: Optional[List[str]] = None) -> str:
    all_rows = ([header] if header else []) + rows
    widths = [max(len(r[i]) for r in all_rows) for i in range(len(all_rows[0]))]

    def line(l: str, m: str, r: str) -> str:
        return l + m.join("─" * (w + 2) for w in widths) + r

    def row(cells: List[str]) -> str:
        return "│" + "│".join(f" {c.ljust(w)} " for c, w in zip(cells, widths)) + "│"

    out = [line("┌", "┬", "┐")]
    if header:
        out += [row(header), line("├", "┼", "┤")]
    out += [row(r) for r in rows]
    out.append(line("└", "┴", "┘"))
    return "\n".join(out)


def fca_home() -> Path:
    return Path(os.environ.get("FCA_HOME", str(Path.home() / ".free-code-agent")))


def load_config() -> Dict:
    try:
        return json.loads((fca_home() / "config.json").read_text())
    except (OSError, ValueError):
        return {}


def ollama_url() -> str:
    host = os.environ.get("OLLAMA_HOST", "127.0.0.1:11434").strip()
    if not host.startswith(("http://", "https://")):
        host = "http://" + host
    host = host.replace("0.0.0.0", "127.0.0.1").rstrip("/")
    if not re.search(r":\d+$", host):
        host += ":11434"
    return host


def http_json(method: str, url: str, payload: Optional[Dict] = None, timeout: float = 5.0) -> Dict:
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode() or "{}")


# --------------------------------------------------------------------------- #
# scan / pick
# --------------------------------------------------------------------------- #
def resolve_hw(args: argparse.Namespace) -> Hardware:
    return apply_overrides(detect_hardware(), getattr(args, "vram", None), getattr(args, "ram", None),
                           getattr(args, "unified", False))


def render_scan(hw: Hardware) -> str:
    budget, mode = memory_budget(hw)
    gpu = ", ".join(f"{g.name} · {g.vram_gb:g} GB" for g in hw.gpus) or (
        "Apple Silicon (unified memory)" if hw.unified else "none detected")
    mode_txt = {"gpu": "GPU (VRAM)", "unified": "Metal (unified memory)", "cpu": "CPU only"}[mode]
    rows = [
        ["OS", hw.os], ["Arch", hw.arch], ["CPU", hw.cpu[:48]], ["Cores", str(hw.cores)],
        ["RAM", f"{hw.ram_gb:g} GB"], ["Free disk", f"{hw.disk_free_gb:g} GB"],
        ["GPU", gpu], ["Accel", mode_txt], ["Model budget", f"{budget:g} GB"],
    ]
    title = bold("fca scan") + (dim("  (simulated profile)") if hw.overridden else "")
    return title + "\n" + table(rows)


def cmd_scan(args: argparse.Namespace) -> int:
    hw = resolve_hw(args)
    if args.json:
        budget, mode = memory_budget(hw)
        print(json.dumps({**asdict(hw), "budget_gb": budget, "mode": mode}, indent=2))
        return 0
    print(render_scan(hw))
    if memory_budget(hw)[1] == "cpu":
        print(dim("  No GPU found: models run on CPU (slower, still $0). Use --vram to simulate a GPU."))
    return 0


def render_pick(p: Pick) -> str:
    rows = []
    for m, ctx in p.table:
        fits = ctx is not None
        mark = "★" if p.model and m.tag == p.model.tag else (OK if fits else "·")
        rows.append([mark, m.tag, m.params, f"{m.size_gb:g} GB", "yes" if m.tools else "no",
                     fmt_ctx(ctx) if fits else "too big"])
    out = [bold("fca pick") + dim(f"  budget {p.budget_gb:g} GB · {p.mode} · KV cache {p.kv}"),
           table(rows, ["", "model", "params", "weights", "tools", "max ctx"])]
    if p.model:
        out += ["",
                green(f"{OK} pick: {p.model.tag}") + f"  {p.model.quant} · {fmt_ctx(p.ctx)} context "
                f"(Ollama default is 4K) · ~{p.need_gb:.1f} GB of {p.budget_gb:g} GB",
                dim(f"  {p.model.note}"),
                dim("  next: fca setup --dry-run")]
    else:
        out += ["", red(f"{BAD} nothing fits in {p.budget_gb:g} GB.") +
                " Smallest option needs ~3 GB free (qwen2.5-coder:3b at 8K)."]
    return "\n".join(out)


def cmd_pick(args: argparse.Namespace) -> int:
    p = pick_model(resolve_hw(args), args.kv, not args.any_model)
    if getattr(args, "json", False):
        print(json.dumps({"model": p.model.tag if p.model else None, "ctx": p.ctx,
                          "budget_gb": p.budget_gb, "mode": p.mode, "kv": p.kv,
                          "need_gb": p.need_gb}, indent=2))
    else:
        print(render_pick(p))
    return 0 if p.model else 1


# --------------------------------------------------------------------------- #
# setup
# --------------------------------------------------------------------------- #
def ollama_install_command(system: Optional[str] = None) -> List[str]:
    system = system or platform.system()
    if system == "Windows":
        return ["winget", "install", "--id", "Ollama.Ollama", "-e"]
    if system == "Darwin":
        return ["brew", "install", "ollama"] if shutil.which("brew") else \
            ["open", "https://ollama.com/download/mac"]
    return ["sh", "-c", "curl -fsSL https://ollama.com/install.sh | sh"]


def build_modelfile(model: Model, ctx: int, budget_gb: float = 0.0, mode: str = "") -> str:
    lines = [
        f"# Generated by free-code-agent (fca) v{__version__} · {REPO_URL}",
        f"# base: {model.name} ({model.params}, {model.quant})"
        + (f" · budget {budget_gb:g} GB {mode}" if budget_gb else ""),
        f"FROM {model.tag}",
        f"PARAMETER num_ctx {ctx}",
        f"PARAMETER temperature {CODING_TEMPERATURE}",
        "PARAMETER top_p 0.9",
        "PARAMETER repeat_penalty 1.05",
        "",
    ]
    return "\n".join(lines)


def _show(cmd: List[str]) -> str:
    return " ".join(f'"{c}"' if " " in c else c for c in cmd)


def _run(cmd: List[str], dry: bool) -> bool:
    print(cyan("  $ ") + _show(cmd) + (dim("   (dry run)") if dry else ""))
    if dry:
        return True
    try:
        return subprocess.run(cmd).returncode == 0
    except OSError as e:
        print(red(f"  {BAD} {e}"))
        return False


def ollama_running() -> Optional[str]:
    try:
        return http_json("GET", ollama_url() + "/api/version", timeout=2.0).get("version", "?")
    except Exception:
        return None


def cmd_setup(args: argparse.Namespace) -> int:
    dry = args.dry_run
    hw = resolve_hw(args)
    p = pick_model(hw, args.kv, not args.any_model)
    model = find_model(args.model) if args.model else p.model
    if args.model and not model:
        model = Model(args.model, args.model, "?", 0.0, "?", 131072, True, 0.1, "custom model")
    if not model:
        print(render_pick(p))
        return 1
    ctx = args.ctx or (p.ctx if model is p.model else best_ctx(model, p.budget_gb, args.kv)) or 8192

    print(bold("fca setup") + dim(f"  {model.tag} · {fmt_ctx(ctx)} ctx · budget {p.budget_gb:g} GB"
                                  + ("  [dry run: nothing is changed]" if dry else "")))

    print(bold("\n1. Ollama"))
    if shutil.which("ollama"):
        print(green(f"  {OK} ollama found") + dim(f" at {shutil.which('ollama')}"))
    else:
        cmd = ollama_install_command()
        if dry:
            print(yellow(f"  {WARN} ollama not found, would install with:"))
            _run(cmd, True)
        elif args.install_ollama:
            if not _run(cmd, False):
                return 1
        else:
            print(red(f"  {BAD} ollama not found.") + " Install it, then re-run fca setup:")
            print("    " + _show(cmd) + dim("   (or run: fca setup --install-ollama)"))
            return 1

    if not dry and not ollama_running():
        print(red(f"  {BAD} Ollama is installed but not running.") +
              " Start it with 'ollama serve' (or open the Ollama app) and re-run.")
        return 1

    print(bold("\n2. Pull model"))
    if model.size_gb and hw.disk_free_gb and hw.disk_free_gb < model.size_gb + 2:
        print(yellow(f"  {WARN} only {hw.disk_free_gb:g} GB free disk, model needs ~{model.size_gb:g} GB"))
    if not _run(["ollama", "pull", model.tag], dry):
        return 1

    print(bold(f"\n3. Tuned Modelfile ({MODEL_ALIAS})"))
    home = fca_home()
    mf_path = home / "Modelfile"
    content = build_modelfile(model, ctx, p.budget_gb, p.mode)
    for line in content.strip().splitlines():
        print(dim("  | ") + line)
    if not dry:
        home.mkdir(parents=True, exist_ok=True)
        mf_path.write_text(content)
        print(green(f"  {OK} wrote {mf_path}"))
    if not _run(["ollama", "create", MODEL_ALIAS, "-f", str(mf_path)], dry):
        return 1

    if not dry:
        (home / "config.json").write_text(json.dumps(
            {"model": model.tag, "alias": MODEL_ALIAS, "num_ctx": ctx, "kv": args.kv,
             "budget_gb": p.budget_gb, "mode": p.mode, "version": __version__}, indent=2))

    print(bold("\n4. Server tuning") + dim("  (fits the bigger context in the same memory)"))
    if args.kv != "f16":
        print(f"  set before 'ollama serve': OLLAMA_FLASH_ATTENTION=1  OLLAMA_KV_CACHE_TYPE={args.kv}")
    else:
        print("  default f16 KV cache, nothing to change")

    print(green(f"\n{OK} {'preview complete' if dry else 'ready'}: {MODEL_ALIAS} = {model.tag} @ {fmt_ctx(ctx)}"))
    print(dim("  next: fca wire claude   (or codex | aider | opencode)"))
    return 0


# --------------------------------------------------------------------------- #
# wire
# --------------------------------------------------------------------------- #
CLIENTS = ("claude", "codex", "aider", "opencode")


def _env(pairs: List[Tuple[str, str]], shell: str) -> List[str]:
    if shell == "powershell":
        return [f'$env:{k} = "{v}"' for k, v in pairs]
    return [f'export {k}="{v}"' for k, v in pairs]


def wire_snippet(client: str, model: str = MODEL_ALIAS, host: str = LOCAL_URL, shell: str = "posix") -> str:
    host = host.rstrip("/")
    if client == "claude":
        env = [("ANTHROPIC_BASE_URL", host), ("ANTHROPIC_AUTH_TOKEN", "ollama"), ("ANTHROPIC_API_KEY", ""),
               ("ANTHROPIC_MODEL", model), ("ANTHROPIC_DEFAULT_HAIKU_MODEL", model),
               ("CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC", "1")]
        return "\n".join(["# Claude Code -> local Ollama (Anthropic-compatible API, Ollama 0.14+)"]
                         + _env(env, shell) + [f"claude --model {model}"])
    if client == "codex":
        env = [("OPENAI_BASE_URL", f"{host}/v1"), ("OPENAI_API_KEY", "ollama")]
        return "\n".join(
            ["# Codex CLI -> local Ollama (OpenAI-compatible API)"] + _env(env, shell) +
            [f"codex --oss -m {model}", "",
             "# or make it permanent in ~/.codex/config.toml:",
             f'model = "{model}"', 'model_provider = "ollama"', "",
             "[model_providers.ollama]", 'name = "Ollama"', f'base_url = "{host}/v1"'])
    if client == "aider":
        env = [("OLLAMA_API_BASE", host)]
        return "\n".join(["# Aider -> local Ollama"] + _env(env, shell) +
                         [f"aider --model ollama_chat/{model}"])
    if client == "opencode":
        cfg = {"$schema": "https://opencode.ai/config.json",
               "provider": {"ollama": {"npm": "@ai-sdk/openai-compatible", "name": "Ollama (local)",
                                       "options": {"baseURL": f"{host}/v1"},
                                       "models": {model: {"name": f"{model} (free-code-agent)"}}}},
               "model": f"ollama/{model}"}
        return "\n".join(["# OpenCode -> save as opencode.json in your project (or ~/.config/opencode/)",
                          json.dumps(cfg, indent=2), "", "opencode"])
    raise ValueError(f"unknown client: {client}")


def cmd_wire(args: argparse.Namespace) -> int:
    shell = args.shell or ("powershell" if platform.system() == "Windows" else "posix")
    targets = CLIENTS if args.client == "all" else (args.client,)
    for i, c in enumerate(targets):
        if i:
            print()
        print(wire_snippet(c, args.model, args.host, shell))
    print(dim(f"\n# $0 cloud billing: every request stays on {args.host}"), file=sys.stderr)
    return 0


# --------------------------------------------------------------------------- #
# bench
# --------------------------------------------------------------------------- #
BENCH_PROMPT = ("Write a Python function merge_intervals(intervals: list[tuple[int, int]]) that merges "
                "overlapping intervals. Include type hints, a short docstring and three pytest tests. "
                "Reply with code only.")


def bench_once(model: str, base: str, num_predict: int = 256, timeout: float = 600.0) -> Dict[str, float]:
    payload = {"model": model, "prompt": BENCH_PROMPT, "stream": True,
               "options": {"temperature": 0, "num_predict": num_predict}}
    req = urllib.request.Request(base + "/api/generate", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.perf_counter()
    ttft = None
    chunks = 0
    final: Dict = {}
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            if not raw.strip():
                continue
            msg = json.loads(raw)
            if msg.get("error"):
                raise RuntimeError(msg["error"])
            if ttft is None and (msg.get("response") or msg.get("thinking")):
                ttft = time.perf_counter() - t0
            if msg.get("response") or msg.get("thinking"):
                chunks += 1
            if msg.get("done"):
                final = msg
                break
    wall = time.perf_counter() - t0
    tokens = final.get("eval_count") or chunks
    eval_s = (final.get("eval_duration") or 0) / 1e9 or max(wall - (ttft or 0), 1e-9)
    return {"ttft_s": round(ttft or wall, 3), "tok_s": round(tokens / eval_s, 1),
            "tokens": tokens, "wall_s": round(wall, 2),
            "load_s": round((final.get("load_duration") or 0) / 1e9, 2)}


def cmd_bench(args: argparse.Namespace) -> int:
    base = args.host.rstrip("/") if args.host else ollama_url()
    if not ollama_running_at(base):
        print(red(f"{BAD} Ollama is not reachable at {base}.") +
              " Start it with 'ollama serve' (or open the Ollama app), then run fca bench again.")
        return 2
    print(bold("fca bench") + dim(f"  {args.model} · {args.runs} run(s) · {args.tokens} tokens · {base}"))
    results = []
    for i in range(args.runs):
        try:
            r = bench_once(args.model, base, args.tokens)
        except urllib.error.HTTPError as e:
            body = e.read().decode(errors="ignore")
            hint = "  run 'fca setup' first" if e.code == 404 else ""
            print(red(f"{BAD} HTTP {e.code}: {body.strip()[:200]}") + hint)
            return 1
        except (urllib.error.URLError, OSError, RuntimeError, ValueError) as e:
            print(red(f"{BAD} benchmark failed: {e}"))
            return 1
        results.append(r)
        print(f"  run {i + 1}: TTFT {r['ttft_s']:.2f}s · {r['tok_s']:.1f} tok/s · {r['tokens']} tokens"
              + (dim(f" · load {r['load_s']:.1f}s") if r["load_s"] > 0.5 else ""))
    best = max(results, key=lambda r: r["tok_s"])
    ttft = min(r["ttft_s"] for r in results)
    print(green(f"{OK} {args.model}: {best['tok_s']:.1f} tok/s · TTFT {ttft:.2f}s") +
          dim("  (measured on this machine, run 2+ is warm)"))
    return 0


def ollama_running_at(base: str) -> bool:
    try:
        http_json("GET", base + "/api/version", timeout=2.0)
        return True
    except Exception:
        return False


# --------------------------------------------------------------------------- #
# doctor
# --------------------------------------------------------------------------- #
def parse_num_ctx(parameters: str) -> Optional[int]:
    m = re.search(r"^\s*num_ctx\s+(\d+)", parameters or "", re.M)
    return int(m.group(1)) if m else None


def run_doctor(base: Optional[str] = None, model: str = MODEL_ALIAS) -> List[Tuple[str, bool, str]]:
    base = base or ollama_url()
    checks: List[Tuple[str, bool, str]] = []
    py_ok = sys.version_info >= (3, 9)
    checks.append(("Python 3.9+", py_ok, platform.python_version()))
    binary = shutil.which("ollama")
    checks.append(("Ollama binary", bool(binary), binary or "not found: https://ollama.com/download"))
    try:
        version = http_json("GET", base + "/api/version", timeout=2.0).get("version", "?")
        checks.append(("Ollama daemon", True, f"v{version} at {base}"))
    except Exception:
        checks.append(("Ollama daemon", False, f"not reachable at {base}: run 'ollama serve'"))
        checks.append((f"{model} model", False, "skipped (daemon down)"))
        checks.append(("Context window", False, "skipped (daemon down)"))
        return checks
    try:
        names = [m.get("name", "") for m in http_json("GET", base + "/api/tags").get("models", [])]
    except Exception:
        names = []
    has = any(n == model or n.startswith(model + ":") for n in names)
    checks.append((f"{model} model", has, "installed" if has else "missing: run 'fca setup'"))
    if has:
        try:
            info = http_json("POST", base + "/api/show", {"model": model})
            ctx = parse_num_ctx(info.get("parameters", ""))
        except Exception:
            ctx = None
        ok = bool(ctx and ctx >= MIN_AGENT_CTX)
        checks.append(("Context window", ok, f"num_ctx {fmt_ctx(ctx)}" if ctx else "num_ctx not set (4K default)"))
    else:
        checks.append(("Context window", False, "skipped (model missing)"))
    return checks


def cmd_doctor(args: argparse.Namespace) -> int:
    checks = run_doctor(args.host, args.model)
    print(bold("fca doctor"))
    for name, ok, detail in checks:
        print(f"  {green(OK) if ok else red(BAD)} {name.ljust(16)} {dim(detail)}")
    cfg = load_config()
    if cfg:
        print(dim(f"  config: {cfg.get('model')} @ {fmt_ctx(cfg.get('num_ctx'))} ({fca_home() / 'config.json'})"))
    good = all(ok for _, ok, _ in checks)
    print(green(f"{OK} all good, your agent is $0/mo") if good else yellow(f"{WARN} fix the items above"))
    return 0 if good else 1


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    hw = argparse.ArgumentParser(add_help=False)
    hw.add_argument("--vram", type=float, metavar="GB", help="simulate a GPU with this much VRAM")
    hw.add_argument("--ram", type=float, metavar="GB", help="simulate this much system RAM")
    hw.add_argument("--unified", action="store_true", help="treat memory as Apple Silicon unified memory")
    sel = argparse.ArgumentParser(add_help=False)
    sel.add_argument("--kv", choices=list(KV_FACTOR), default="q8_0", help="KV cache type (default q8_0)")
    sel.add_argument("--any-model", action="store_true", help="also allow models without tool calling")

    p = argparse.ArgumentParser(
        prog="fca", parents=[hw, sel],
        description="free-code-agent: your own $0/mo local AI coding agent.",
        epilog="examples:\n  fca scan\n  fca pick --vram 24\n  fca setup --dry-run\n  fca wire claude\n"
               "  fca bench\n  fca doctor",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--version", action="version", version=f"fca {__version__}")
    p.add_argument("--no-color", action="store_true", help="disable colors")
    p.add_argument("--dry-run", action="store_true", help="preview: scan + pick, change nothing")
    sub = p.add_subparsers(dest="cmd", metavar="command")

    s = sub.add_parser("scan", parents=[hw], help="detect OS, CPU, RAM, disk and GPU/VRAM")
    s.add_argument("--json", action="store_true")
    s = sub.add_parser("pick", parents=[hw, sel], help="pick the strongest coding model that fits")
    s.add_argument("--json", action="store_true")
    s = sub.add_parser("setup", parents=[hw, sel], help="install Ollama, pull model, create tuned fca-coder")
    s.add_argument("--dry-run", action="store_true", help="print every step, change nothing")
    s.add_argument("--model", help="override the picked model tag")
    s.add_argument("--ctx", type=int, help="override context length (tokens)")
    s.add_argument("--install-ollama", action="store_true", help="run the official installer if missing")
    s = sub.add_parser("wire", help="print config for claude | codex | aider | opencode")
    s.add_argument("client", choices=list(CLIENTS) + ["all"])
    s.add_argument("--model", default=MODEL_ALIAS)
    s.add_argument("--host", default=LOCAL_URL)
    s.add_argument("--shell", choices=["posix", "powershell"])
    s = sub.add_parser("bench", help="measure TTFT and tok/s on a standard coding prompt")
    s.add_argument("--model", default=MODEL_ALIAS)
    s.add_argument("--host", default=None)
    s.add_argument("--runs", type=int, default=2)
    s.add_argument("--tokens", type=int, default=256)
    s = sub.add_parser("doctor", help="check Python, Ollama, fca-coder and its context window")
    s.add_argument("--model", default=MODEL_ALIAS)
    s.add_argument("--host", default=None)
    return p


def main(argv: Optional[List[str]] = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        except Exception:
            pass
    args = build_parser().parse_args(argv)
    Style.on = sys.stdout.isatty() and not args.no_color and "NO_COLOR" not in os.environ
    if args.cmd is None:
        args.json = False
        print(render_scan(resolve_hw(args)) + "\n")
        return cmd_pick(args)
    return {"scan": cmd_scan, "pick": cmd_pick, "setup": cmd_setup, "wire": cmd_wire,
            "bench": cmd_bench, "doctor": cmd_doctor}[args.cmd](args)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
