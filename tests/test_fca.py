"""Tests for free-code-agent (fca). Run: pytest -v"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import fca  # noqa: E402


def hw(vram=0.0, ram=32.0, unified=False):
    h = fca.Hardware(os="Linux test", arch="x86_64", cpu="Test CPU", cores=8, ram_gb=ram, disk_free_gb=500.0)
    return fca.apply_overrides(h, vram if vram else None, ram, unified)


def run_cli(*args, env_home=None):
    env = dict(os.environ, NO_COLOR="1")
    if env_home:
        env["FCA_HOME"] = str(env_home)
    return subprocess.run([sys.executable, str(ROOT / "fca.py"), *args],
                          capture_output=True, text=True, env=env, timeout=60)


# ---------------------------------------------------------------- parsing
def test_parse_nvidia_single():
    gpus = fca.parse_nvidia_smi("NVIDIA GeForce RTX 4090, 24564\n")
    assert len(gpus) == 1
    assert gpus[0].name == "NVIDIA GeForce RTX 4090"
    assert gpus[0].vram_gb == pytest.approx(23.99, abs=0.01)
    assert gpus[0].vendor == "nvidia"


def test_parse_nvidia_multi_gpu_sums_vram():
    text = "NVIDIA RTX 3090, 24576\nNVIDIA RTX 3090, 24576\n"
    h = fca.Hardware("Linux", "x86_64", "cpu", 16, 64, 100, fca.parse_nvidia_smi(text))
    assert h.vram_gb == pytest.approx(48.0)


def test_parse_nvidia_garbage():
    assert fca.parse_nvidia_smi("") == []
    assert fca.parse_nvidia_smi("No devices were found") == []


def test_parse_rocm_smi():
    text = ("device,VRAM Total Memory (B),VRAM Total Used Memory (B)\n"
            "card0,25753026560,12345678\n")
    gpus = fca.parse_rocm_smi(text)
    assert len(gpus) == 1 and gpus[0].vendor == "amd"
    assert gpus[0].vram_gb == pytest.approx(23.98, abs=0.01)


def test_parse_meminfo_and_memsize():
    assert fca.parse_meminfo("MemTotal:       16384000 kB\nMemFree: 1 kB\n") == pytest.approx(15.63, abs=0.02)
    assert fca.parse_memsize("68719476736\n") == 64.0
    assert fca.parse_memsize("nope") == 0.0
    assert fca.parse_meminfo("") == 0.0


def test_detect_hardware_with_fake_runner(monkeypatch):
    monkeypatch.setattr(fca.platform, "system", lambda: "Linux")
    monkeypatch.setattr(fca.platform, "machine", lambda: "x86_64")

    def runner(cmd):
        if cmd[0] == "nvidia-smi":
            return "NVIDIA GeForce RTX 4080, 16376\n"
        return None

    h = fca.detect_hardware(runner)
    assert h.gpus and h.gpus[0].vram_gb == pytest.approx(15.99, abs=0.01)
    assert fca.memory_budget(h)[1] == "gpu"


def test_detect_hardware_rocm_fallback(monkeypatch):
    monkeypatch.setattr(fca.platform, "system", lambda: "Linux")
    monkeypatch.setattr(fca.platform, "machine", lambda: "x86_64")

    def runner(cmd):
        if cmd[0] == "rocm-smi":
            return "device,VRAM Total Memory (B),VRAM Total Used Memory (B)\ncard0,17163091968,0\n"
        return None

    h = fca.detect_hardware(runner)
    assert h.gpus[0].vendor == "amd"


def test_detect_apple_silicon(monkeypatch):
    monkeypatch.setattr(fca.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(fca.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(fca.platform, "mac_ver", lambda: ("15.2", ("", "", ""), "arm64"))

    def runner(cmd):
        if cmd[:3] == ["sysctl", "-n", "hw.memsize"]:
            return "38654705664\n"
        if cmd[:3] == ["sysctl", "-n", "machdep.cpu.brand_string"]:
            return "Apple M3 Pro\n"
        return None

    h = fca.detect_hardware(runner)
    assert h.unified and h.ram_gb == 36.0 and h.cpu == "Apple M3 Pro"
    budget, mode = fca.memory_budget(h)
    assert mode == "unified" and budget == pytest.approx(25.2)


# ---------------------------------------------------------------- selection
@pytest.mark.parametrize("vram,tag,ctx", [
    (8, "qwen2.5-coder:7b", 32768),
    (16, "qwen2.5-coder:14b", 32768),
    (24, "qwen3-coder:30b", 65536),
    (48, "qwen3-coder:30b", 131072),
    (64, "qwen3-coder:30b", 131072),
])
def test_pick_gpu_profiles(vram, tag, ctx):
    p = fca.pick_model(hw(vram=vram))
    assert p.model.tag == tag
    assert p.ctx == ctx
    assert p.mode == "gpu"
    assert p.need_gb <= vram


def test_pick_cpu_only_8gb_ram():
    p = fca.pick_model(hw(ram=8))
    assert p.mode == "cpu"
    assert p.model.tag == "qwen2.5-coder:3b"


def test_pick_unified_mac_64gb():
    p = fca.pick_model(hw(ram=64, unified=True))
    assert p.mode == "unified"
    assert p.model.tag == "qwen3-coder:30b" and p.ctx == 131072


def test_pick_nothing_fits():
    p = fca.pick_model(hw(vram=2))
    assert p.model is None and p.ctx is None


def test_pick_requires_tools_by_default():
    for vram in (8, 12, 16, 24, 48):
        assert fca.pick_model(hw(vram=vram)).model.tools


def test_any_model_still_prefers_stronger_tools_model():
    assert fca.pick_model(hw(vram=24), require_tools=False).model.tag == "qwen3-coder:30b"


def test_prefers_16k_over_bigger_model_at_8k():
    # devstral fits 16 GB only at 8K; a 14B at 32K is the better agent
    p = fca.pick_model(hw(vram=16))
    assert p.ctx >= fca.MIN_AGENT_CTX


# ---------------------------------------------------------------- context sizing
def test_required_gb_grows_with_ctx():
    m = fca.find_model("qwen3-coder:30b")
    assert fca.required_gb(m, 16384) < fca.required_gb(m, 65536) < fca.required_gb(m, 131072)


def test_kv_quant_halves_cache():
    m = fca.find_model("qwen2.5-coder:14b")
    f16 = fca.required_gb(m, 32768, "f16") - m.size_gb - fca.OVERHEAD_GB
    q8 = fca.required_gb(m, 32768, "q8_0") - m.size_gb - fca.OVERHEAD_GB
    assert q8 == pytest.approx(f16 / 2, abs=0.02)


def test_best_ctx_respects_native_max():
    m = fca.find_model("qwen2.5-coder:7b")
    assert fca.best_ctx(m, 200) == 32768  # never above the model's 32K native window


def test_best_ctx_beats_default_and_returns_none_when_too_small():
    m = fca.find_model("qwen3-coder:30b")
    assert fca.best_ctx(m, 24) == 65536
    assert fca.best_ctx(m, 10) is None


def test_ctx_always_in_supported_range():
    for vram in range(4, 97, 4):
        p = fca.pick_model(hw(vram=vram))
        if p.model:
            assert 8192 <= p.ctx <= 131072


def test_catalog_is_sane():
    tags = [m.tag for m in fca.CATALOG]
    assert len(tags) == len(set(tags)) == 8
    for m in fca.CATALOG:
        assert m.size_gb > 0 and m.max_ctx >= 32768 and m.kv_gb_per_1k > 0


# ---------------------------------------------------------------- Modelfile
def test_build_modelfile():
    m = fca.find_model("qwen3-coder:30b")
    text = fca.build_modelfile(m, 65536, 24, "gpu")
    assert "FROM qwen3-coder:30b" in text
    assert "PARAMETER num_ctx 65536" in text
    assert "PARAMETER temperature 0.2" in text
    assert fca.parse_num_ctx(text.replace("PARAMETER ", "")) == 65536


# ---------------------------------------------------------------- wire
def test_wire_claude():
    s = fca.wire_snippet("claude")
    assert 'export ANTHROPIC_BASE_URL="http://localhost:11434"' in s
    assert 'export ANTHROPIC_AUTH_TOKEN="ollama"' in s
    assert "claude --model fca-coder" in s


def test_wire_codex():
    s = fca.wire_snippet("codex")
    assert 'export OPENAI_BASE_URL="http://localhost:11434/v1"' in s
    assert 'export OPENAI_API_KEY="ollama"' in s
    assert "[model_providers.ollama]" in s and "codex --oss -m fca-coder" in s


def test_wire_aider():
    s = fca.wire_snippet("aider")
    assert "aider --model ollama_chat/fca-coder" in s
    assert "OLLAMA_API_BASE" in s


def test_wire_opencode_is_valid_json():
    s = fca.wire_snippet("opencode")
    cfg = json.loads(s[s.index("{"): s.rindex("}") + 1])
    assert cfg["provider"]["ollama"]["options"]["baseURL"] == "http://localhost:11434/v1"
    assert "fca-coder" in cfg["provider"]["ollama"]["models"]


def test_wire_powershell_and_custom_host():
    s = fca.wire_snippet("claude", host="http://10.0.0.5:11434/", shell="powershell")
    assert '$env:ANTHROPIC_BASE_URL = "http://10.0.0.5:11434"' in s


def test_wire_unknown_client():
    with pytest.raises(ValueError):
        fca.wire_snippet("notepad")


# ---------------------------------------------------------------- doctor
def fake_http(routes):
    def _http(method, url, payload=None, timeout=5.0):
        for suffix, value in routes.items():
            if url.endswith(suffix):
                if isinstance(value, Exception):
                    raise value
                return value
        raise OSError("no route")
    return _http


def test_doctor_all_good(monkeypatch):
    monkeypatch.setattr(fca.shutil, "which", lambda name: "/usr/local/bin/ollama")
    monkeypatch.setattr(fca, "http_json", fake_http({
        "/api/version": {"version": "0.14.2"},
        "/api/tags": {"models": [{"name": "fca-coder:latest"}]},
        "/api/show": {"parameters": "num_ctx                        65536\ntemperature 0.2"},
    }))
    checks = fca.run_doctor("http://127.0.0.1:11434")
    assert all(ok for _, ok, _ in checks), checks
    assert any("64K" in d for _, _, d in checks)


def test_doctor_daemon_down(monkeypatch):
    monkeypatch.setattr(fca.shutil, "which", lambda name: None)
    monkeypatch.setattr(fca, "http_json", fake_http({"/api/version": OSError("refused")}))
    checks = dict((n, ok) for n, ok, _ in fca.run_doctor("http://127.0.0.1:11434"))
    assert checks["Python 3.9+"] is True
    assert checks["Ollama binary"] is False and checks["Ollama daemon"] is False


def test_doctor_model_missing(monkeypatch):
    monkeypatch.setattr(fca.shutil, "which", lambda name: "/usr/bin/ollama")
    monkeypatch.setattr(fca, "http_json", fake_http({
        "/api/version": {"version": "0.14.2"},
        "/api/tags": {"models": [{"name": "llama3:8b"}]},
    }))
    checks = dict((n, ok) for n, ok, _ in fca.run_doctor("http://x:11434"))
    assert checks["fca-coder model"] is False and checks["Context window"] is False


def test_doctor_small_ctx_fails(monkeypatch):
    monkeypatch.setattr(fca.shutil, "which", lambda name: "/usr/bin/ollama")
    monkeypatch.setattr(fca, "http_json", fake_http({
        "/api/version": {"version": "0.14.2"},
        "/api/tags": {"models": [{"name": "fca-coder:latest"}]},
        "/api/show": {"parameters": "num_ctx 4096"},
    }))
    checks = dict((n, ok) for n, ok, _ in fca.run_doctor("http://x:11434"))
    assert checks["Context window"] is False


def test_ollama_url_normalization(monkeypatch):
    monkeypatch.setenv("OLLAMA_HOST", "0.0.0.0")
    assert fca.ollama_url() == "http://127.0.0.1:11434"
    monkeypatch.setenv("OLLAMA_HOST", "http://gpu-box:11434/")
    assert fca.ollama_url() == "http://gpu-box:11434"


# ---------------------------------------------------------------- CLI
def test_cli_help():
    r = run_cli("--help")
    assert r.returncode == 0 and "scan" in r.stdout and "wire" in r.stdout


def test_cli_scan_json():
    r = run_cli("scan", "--json", "--vram", "24")
    data = json.loads(r.stdout)
    assert r.returncode == 0 and data["mode"] == "gpu" and data["budget_gb"] == 24.0


def test_cli_pick_vram_24():
    r = run_cli("pick", "--vram", "24")
    assert r.returncode == 0
    assert "pick: qwen3-coder:30b" in r.stdout and "64K" in r.stdout


def test_cli_top_level_dry_run():
    r = run_cli("--dry-run", "--vram", "16")
    assert r.returncode == 0 and "fca scan" in r.stdout and "pick: qwen2.5-coder:14b" in r.stdout


def test_cli_setup_dry_run_changes_nothing(tmp_path):
    home = tmp_path / "fca-home"
    r = run_cli("setup", "--dry-run", "--vram", "24", env_home=home)
    assert r.returncode == 0, r.stderr
    assert "ollama pull qwen3-coder:30b" in r.stdout
    assert "ollama create fca-coder" in r.stdout
    assert "PARAMETER num_ctx 65536" in r.stdout
    assert not home.exists()


def test_cli_setup_dry_run_model_override(tmp_path):
    r = run_cli("setup", "--dry-run", "--vram", "48", "--model", "devstral:24b", "--ctx", "32768",
                env_home=tmp_path / "h")
    assert r.returncode == 0 and "FROM devstral:24b" in r.stdout and "num_ctx 32768" in r.stdout


@pytest.mark.parametrize("client,needle", [
    ("claude", "ANTHROPIC_BASE_URL"), ("codex", "OPENAI_BASE_URL"),
    ("aider", "ollama_chat/fca-coder"), ("opencode", "@ai-sdk/openai-compatible"),
])
def test_cli_wire_all_clients(client, needle):
    r = run_cli("wire", client, "--shell", "posix")
    assert r.returncode == 0 and needle in r.stdout


def test_cli_bench_without_ollama():
    r = run_cli("bench", "--host", "http://127.0.0.1:9")
    assert r.returncode == 2 and "not reachable" in r.stdout


def test_cli_doctor_without_ollama():
    r = run_cli("doctor", "--host", "http://127.0.0.1:9")
    assert r.returncode == 1 and "Ollama daemon" in r.stdout
