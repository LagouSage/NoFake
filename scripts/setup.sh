#!/bin/sh
# Run with sh scripts/setup.sh from a trusted NoFake checkout.
set -eu
umask 077
CDPATH='' cd -P "$(dirname "$0")/.."
unset PYTHONHOME PYTHONPATH VIRTUAL_ENV UV_SYSTEM_PYTHON UV_TARGET UV_PREFIX
export PYTHONUTF8=1 PYTHONNOUSERSITE=1
python="$PWD/.venv/bin/python"
runtime="$PWD/workspace/.runtime"
marker=workspace/.nofake-setup-v1
uv=

fail() {
    printf 'NoFake: %s\n' "$*" >&2
    exit 1
}

need_install() {
    [ "${NOFAKE_OFFLINE:-0}" != 1 ] || fail "Offline. Run setup online to install missing components."
    mkdir -p "$runtime"
    export UV_PYTHON_INSTALL_DIR="$runtime/python" UV_PYTHON_BIN_DIR="$runtime/bin" UV_CACHE_DIR="$runtime/cache"
}

# A private, short-lived executable. Verify the SHA-256 of the pinned release
# (encoded as Base64) before extracting just the uv binary.
get_uv() {
    [ -z "$uv" ] || return 0
    version=0.14.0
    case "$(uname -s)-$(uname -m)" in
        Darwin-x86_64) target=x86_64-apple-darwin
            digest='B/257ixH91ppCqESSZpHeV0W9NTGAD4fsDnRKaf3X0U=' ;;
        Darwin-arm64) target=aarch64-apple-darwin
            digest='nymj8ir/dxy1aV614/d+NZF35tCeoCeLCqOSjsa2P7E=' ;;
        Linux-x86_64) target=x86_64-unknown-linux-gnu
            digest='XvCZQ0h1qckXjbTG0Fi4KfmwYZqvkljuON7ISKzCFrk=' ;;
        Linux-aarch64) target=aarch64-unknown-linux-gnu
            digest='jAL67Y7KH7qZGUqe5WxHlf942JS7KFWcwomCV9eoj+8=' ;;
        *) fail "No automatic Python download for this platform. Install Python 3.13 with venv and pip." ;;
    esac
    for tool in curl openssl tar; do
        command -v "$tool" >/dev/null || fail "Missing $tool for the verified Python download."
    done
    bootstrap=$(mktemp -d "$runtime/bootstrap.XXXXXXXX")
    archive="$bootstrap/uv.tar.gz"
    uv="$bootstrap/uv"
    trap 'rm -f "$archive" "$uv"; rmdir "$bootstrap"' 0
    printf 'Downloading uv %s for %s from GitHub.\n' "$version" "$target"
    curl -q -fsSL --proto '=https' --proto-redir '=https' --connect-timeout 20 --retry 2 \
        -o "$archive" "https://github.com/astral-sh/uv/releases/download/$version/uv-$target.tar.gz"
    actual=$(openssl dgst -sha256 -binary "$archive" | openssl base64 -A)
    [ "$actual" = "$digest" ] || fail "uv checksum mismatch. Download discarded."
    tar -xzOf "$archive" "uv-$target/uv" > "$uv"
    chmod 700 "$uv"
}

make_environment() {
    need_install
    for candidate in python3.13 python3; do
        path=$(command -v "$candidate") || continue
        # Avoid triggering the macOS developer tools prompt.
        if [ "$(uname -s)" = Darwin ] && [ "$path" = /usr/bin/python3 ]; then continue; fi
        if "$path" -IB -c 'import sys, venv, ensurepip; sys.exit(sys.version_info[:2] != (3, 13) or sys.maxsize < 2**32)' 2>/dev/null; then
            printf 'Creating .venv with the available Python 3.13.\n'
            "$path" -IB -m venv .venv
            return
        fi
    done
    get_uv
    "$uv" --no-config venv --managed-python --python 3.13 --no-project .venv
}

nofake() {
    "$python" -B -X utf8 nofake.py "$@"
}

for path in .venv .venv/bin .venv/pyvenv.cfg workspace "$runtime" "$runtime/python" "$runtime/bin" "$runtime/cache" "$marker"; do
    [ ! -L "$path" ] || fail "Refusing a linked setup path: $path"
done

fresh=0
if [ ! -e .venv ]; then
    make_environment
    fresh=1
fi
[ -f .venv/pyvenv.cfg ] && [ -x "$python" ] || fail "Incomplete .venv. Preserve it and use a fresh folder."
"$python" -IB -c '
import sys
from pathlib import Path
cfg = Path(".venv/pyvenv.cfg").read_text(encoding="utf-8").lower().splitlines()
isolated = [v.strip() for k, _, v in (line.partition("=") for line in cfg)
            if k.strip() == "include-system-site-packages"] == ["false"]
sys.exit(not (isolated and sys.prefix != sys.base_prefix and Path(".venv").samefile(sys.prefix)))
' || fail "Expected an isolated project .venv. Existing environment left in place."

if [ "$fresh" = 1 ] || ! nofake check; then
    need_install
    printf 'Installing NoFake dependencies in .venv.\n'
    if "$python" -IB -m pip --version >/dev/null 2>&1; then
        PIP_CONFIG_FILE=/dev/null "$python" -IB -m pip --isolated --disable-pip-version-check \
            install --no-cache-dir --only-binary :all: -r requirements.txt
    else
        get_uv
        "$uv" --no-config pip install --python "$python" --only-binary :all: -r requirements.txt
    fi
    nofake check
fi
nofake init
if [ ! -e "$marker" ]; then
    nofake demo
    (set -C; : > "$marker")
fi
printf 'NoFake ready. Python: %s\n' "$python"
