"""Keep secrets in .env encrypted with Windows DPAPI, so the file is useless if copied off this PC or account.

    python -m trade_ideas.core.env_crypto status              # which .env values are encrypted (never prints them)
    python -m trade_ideas.core.env_crypto encrypt             # encrypt every *KEY / *SECRET / *PASSWORD / *TOKEN value
    python -m trade_ideas.core.env_crypto encrypt SMTP_PASSWORD
    python -m trade_ideas.core.env_crypto decrypt SMTP_PASSWORD   # back to plain text (e.g. to move to another PC)

An encrypted value looks like ``SMTP_PASSWORD=dpapi:AQAAANCMnd8B...``. settings.py decrypts such values when it loads
.env, so the app, the pipeline and the scheduled tasks see the plain value. DPAPI ties the value to your Windows
account on this PC: no key file to keep, but another account or PC can't read it (decrypt first, then move it).
It protects the file (backups, a copy sent by mistake, a sync folder), not against programs running as you.
To change a value, replace the whole ``dpapi:...`` text with the new plain value and run ``encrypt`` again.
"""

from __future__ import annotations

import argparse
import base64
import os
import re
import sys
from pathlib import Path

PREFIX = "dpapi:"
_ENTROPY = b"x_trade_scraper .env"  # app-specific: another program's DPAPI call can't decrypt these by accident
SECRET_NAME = re.compile(r"(KEY|SECRET|PASSWORD|TOKEN)(_\d+)?$")
ENV_PATH = Path(__file__).resolve().parents[2] / ".env"


class SecretError(RuntimeError):
    """A value couldn't be encrypted or decrypted (wrong Windows account or PC, or not Windows)."""


def _dpapi(data: bytes, *, protect: bool) -> bytes:
    if os.name != "nt":
        raise SecretError("encrypted .env values need Windows (DPAPI)")
    import ctypes
    from ctypes import wintypes

    class Blob(ctypes.Structure):
        _fields_ = [("cbData", wintypes.DWORD), ("pbData", ctypes.POINTER(ctypes.c_char))]

    def blob(raw: bytes) -> Blob:
        buffer = ctypes.create_string_buffer(raw, len(raw))
        return Blob(len(raw), ctypes.cast(buffer, ctypes.POINTER(ctypes.c_char)))

    crypt32, kernel32 = ctypes.windll.crypt32, ctypes.windll.kernel32
    source, entropy, out = blob(data), blob(_ENTROPY), Blob()
    call = crypt32.CryptProtectData if protect else crypt32.CryptUnprotectData
    # CRYPTPROTECT_UI_FORBIDDEN: never show a prompt (the scheduled tasks run unattended)
    if not call(ctypes.byref(source), None, ctypes.byref(entropy), None, None, 0x1, ctypes.byref(out)):
        raise SecretError("Windows couldn't " + ("encrypt" if protect else "decrypt") + " the value "
                          "(it was encrypted by another Windows account or PC?)")
    try:
        return ctypes.string_at(out.pbData, out.cbData)
    finally:
        kernel32.LocalFree(out.pbData)


def encrypt(text: str) -> str:
    return PREFIX + base64.b64encode(_dpapi(text.encode("utf-8"), protect=True)).decode("ascii")


def decrypt(value: str) -> str:
    if not value.startswith(PREFIX):
        return value
    try:
        raw = base64.b64decode(value[len(PREFIX):], validate=True)
    except ValueError as error:
        raise SecretError("the dpapi: value is damaged (not base64)") from error
    return _dpapi(raw, protect=False).decode("utf-8")


def decrypt_environ() -> list[str]:
    """Replace every encrypted environment value with its plain text; returns the names that couldn't be decrypted
    (those are cleared, so a dpapi: string is never sent anywhere as if it were the password)."""
    failed = []
    for name, value in list(os.environ.items()):
        if value.startswith(PREFIX):
            try:
                os.environ[name] = decrypt(value)
            except SecretError:
                os.environ[name] = ""
                failed.append(name)
    if failed:
        print(f"Couldn't decrypt {', '.join(failed)} from .env (encrypted by another Windows account or PC?). "
              "Put the plain value back and run: python -m trade_ideas.core.env_crypto encrypt", file=sys.stderr)
    return failed


_LINE = re.compile(r"^(\s*(?:export\s+)?)([A-Za-z_][A-Za-z0-9_]*)(\s*=\s*)(.*?)(\s*)$")


def _unquote(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
        return value[1:-1]
    return value


def rewrite(path: Path, names: list[str] | None, *, to_encrypted: bool) -> list[str]:
    """Encrypt (or decrypt) the named .env values in place, keeping every other line and the line endings.
    `names` None = every secret-looking name. Returns the names changed."""
    raw = path.read_bytes()
    newline = "\r\n" if b"\r\n" in raw else "\n"
    lines = raw.decode("utf-8").splitlines()
    changed: list[str] = []
    for index, line in enumerate(lines):
        match = _LINE.match(line)
        if not match or line.lstrip().startswith("#"):
            continue
        lead, name, equals, value, trail = match.groups()
        if names is not None and name not in names:
            continue
        if names is None and not SECRET_NAME.search(name):
            continue
        plain = _unquote(value)
        if to_encrypted and plain and not plain.startswith(PREFIX):
            lines[index] = f"{lead}{name}{equals}{encrypt(plain)}{trail}"
        elif not to_encrypted and plain.startswith(PREFIX):
            lines[index] = f"{lead}{name}{equals}{decrypt(plain)}{trail}"
        else:
            continue
        changed.append(name)
    if changed:
        temporary = path.with_name(path.name + ".tmp")
        temporary.write_bytes((newline.join(lines) + newline).encode("utf-8"))
        temporary.replace(path)
    return changed


def status(path: Path) -> list[tuple[str, str]]:
    """(name, "encrypted" | "plain" | "empty") for each .env value, without the values."""
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        match = _LINE.match(line)
        if match and not line.lstrip().startswith("#"):
            value = _unquote(match.group(4))
            rows.append((match.group(2), "encrypted" if value.startswith(PREFIX) else "plain" if value else "empty"))
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=["status", "encrypt", "decrypt"])
    parser.add_argument("names", nargs="*", help="which .env names (default: every *KEY/*SECRET/*PASSWORD/*TOKEN)")
    parser.add_argument("--env", type=Path, default=ENV_PATH, help="the .env file (default: the project's)")
    args = parser.parse_args(argv)
    if args.action == "status":
        for name, state in status(args.env):
            print(f"{name:28} {state}{'  <- secret, not encrypted' if state == 'plain' and SECRET_NAME.search(name) else ''}")
        return 0
    try:
        changed = rewrite(args.env, args.names or None, to_encrypted=args.action == "encrypt")
    except SecretError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    print(f"{args.action}ed: {', '.join(changed)}" if changed else "nothing to change")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
