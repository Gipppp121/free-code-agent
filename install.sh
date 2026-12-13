#!/usr/bin/env sh
# free-code-agent installer (macOS / Linux)
#   curl -fsSL https://raw.githubusercontent.com/Gipppp121/free-code-agent/main/install.sh | bash
# Installs fca into ~/.free-code-agent and links it to ~/.local/bin/fca. No sudo, nothing else touched.
set -eu

REPO_RAW="${FCA_REPO_RAW:-https://raw.githubusercontent.com/Gipppp121/free-code-agent/main}"
FCA_DIR="${FCA_DIR:-$HOME/.free-code-agent}"
BIN_DIR="${FCA_BIN_DIR:-$HOME/.local/bin}"

say() { printf '\033[1m%s\033[0m\n' "$*"; }
die() { printf '\033[31m✗ %s\033[0m\n' "$*" >&2; exit 1; }

PY="$(command -v python3 || true)"
[ -n "$PY" ] || die "python3 not found. Install Python 3.9+ first."
"$PY" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 9) else 1)' || die "Python 3.9+ required."

mkdir -p "$FCA_DIR" "$BIN_DIR"

# When run from a clone (./install.sh), install the local copy instead of downloading.
SRC_DIR=""
case "$0" in
  */install.sh|install.sh) SRC_DIR="$(cd "$(dirname "$0")" && pwd)" ;;
esac
if [ -n "$SRC_DIR" ] && [ -f "$SRC_DIR/fca.py" ]; then
  say "→ installing from local checkout $SRC_DIR"
  cp "$SRC_DIR/fca.py" "$FCA_DIR/fca.py"
elif command -v curl >/dev/null 2>&1; then
  say "→ downloading fca.py"
  curl -fsSL "$REPO_RAW/fca.py" -o "$FCA_DIR/fca.py"
elif command -v wget >/dev/null 2>&1; then
  say "→ downloading fca.py"
  wget -qO "$FCA_DIR/fca.py" "$REPO_RAW/fca.py"
else
  die "need curl or wget"
fi

chmod +x "$FCA_DIR/fca.py"
ln -sf "$FCA_DIR/fca.py" "$BIN_DIR/fca"
printf '\033[32m✓ installed fca → %s\033[0m\n' "$BIN_DIR/fca"

case ":$PATH:" in
  *":$BIN_DIR:"*) ;;
  *) echo "  add to PATH:  export PATH=\"$BIN_DIR:\$PATH\"   (put it in your ~/.bashrc or ~/.zshrc)" ;;
esac

echo
"$PY" "$FCA_DIR/fca.py" --dry-run || true
echo
say "next:  fca setup   →   fca wire claude"
