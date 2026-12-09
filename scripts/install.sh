#!/bin/sh
# Install the native `sculta` CLI and `sculta-mcp` server from the latest GitHub Release.
# Linux (x86_64, aarch64; static musl) and macOS (Apple Silicon, Intel).
#
#   curl -fsSL https://raw.githubusercontent.com/wrong-nebula/sculta/main/scripts/install.sh | sh
#
# Env: SCULTA_VERSION=v0.4.7 (default: latest), SCULTA_INSTALL_DIR (default: ~/.local/bin).
# Windows: use scripts/install.ps1. Anywhere with Node 18+: `npx -y sculta-3d`.
set -eu

REPO="wrong-nebula/sculta"
VERSION="${SCULTA_VERSION:-latest}"
DIR="${SCULTA_INSTALL_DIR:-$HOME/.local/bin}"

os=$(uname -s)
arch=$(uname -m)
case "$arch" in
  x86_64|amd64) arch=x86_64 ;;
  arm64|aarch64) arch=aarch64 ;;
  *) echo "sculta: unsupported CPU '$arch'; use 'npx -y sculta-3d' instead" >&2; exit 1 ;;
esac
case "$os" in
  Linux) asset="sculta-linux-$arch-musl.tar.gz" ;;
  Darwin) asset="sculta-macos-$arch.tar.gz" ;;
  *) echo "sculta: unsupported OS '$os'; on Windows run scripts/install.ps1, or use 'npx -y sculta-3d'" >&2; exit 1 ;;
esac

if [ "$VERSION" = latest ]; then
  url="https://github.com/$REPO/releases/latest/download/$asset"
else
  url="https://github.com/$REPO/releases/download/$VERSION/$asset"
fi

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
echo "sculta: downloading $url"
if command -v curl >/dev/null 2>&1; then
  curl -fsSL "$url" -o "$tmp/$asset"
else
  wget -qO "$tmp/$asset" "$url"
fi
tar -xzf "$tmp/$asset" -C "$tmp"

mkdir -p "$DIR"
for bin in sculta sculta-mcp; do
  if [ -f "$tmp/$bin" ]; then
    install -m 0755 "$tmp/$bin" "$DIR/$bin"
    echo "sculta: installed $DIR/$bin"
  fi
done
# Downloads through curl carry no quarantine flag, but clear it in case a browser fetched the tarball.
if [ "$os" = Darwin ] && command -v xattr >/dev/null 2>&1; then
  xattr -d com.apple.quarantine "$DIR/sculta" "$DIR/sculta-mcp" 2>/dev/null || true
fi

"$DIR/sculta" --version
case ":$PATH:" in
  *":$DIR:"*) ;;
  *) echo "sculta: add $DIR to your PATH, e.g.  export PATH=\"$DIR:\$PATH\"" ;;
esac
