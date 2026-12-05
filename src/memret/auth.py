"""Who may call the service, and for which owners: API keys, kept only as hashes.

Phase 7's service listened on 127.0.0.1 only, so anyone who could reach it was
already on the machine. Serving it on a network changes that: the owner named
in a request is just a string the caller chose, so without keys anyone could
read or forget anyone's memory. Here every request on the network carries a
key, and a key names the owners it may use.

    Authorization: Bearer mr_…            the key, sent with every request
    MEMRET_KEYS='[{"name": "laptop", "sha256": "…", "owners": ["kv"], "admin": false}]'

- A key is 32 random bytes from `secrets`, shown once by `python -m memret.auth
  new` and never stored: the service keeps only its SHA-256. A fast hash is
  right here, unlike for passwords: a password is guessable, so it needs a slow
  hash, but no one can guess 256 random bits, fast hash or not. A leaked
  MEMRET_KEYS therefore gives away no key.
- Checking compares the presented key's hash with every entry using
  hmac.compare_digest and no early exit, so the time taken says nothing about
  which entry, or how much of one, matched.
- `owners` lists the owners a key may read, write and forget; ["*"] is every
  owner. `admin` adds backups and model migrations, which act on the whole store.
- The check runs in the service (`require_owner`), not only in the HTTP routes,
  so the MCP tools are covered by the same code: the HTTP layer authenticates
  and puts the caller in a context variable that the service reads.

With no MEMRET_KEYS the service has no keys and checks nothing, and
`memret.serve` refuses to listen anywhere but loopback.
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import os
import re
import secrets
import sys
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path

PREFIX = "mr_"
_HEX64 = re.compile(r"^[0-9a-f]{64}$")


class Forbidden(Exception):
    """A valid key asked for an owner, or an operation, it was not given."""


@dataclass(frozen=True)
class Principal:
    """The caller behind a key: its name (for the log, never the key itself) and what it may touch."""
    name: str
    owners: frozenset[str] | None  # None: every owner
    admin: bool = False

    def may_use(self, owner: str) -> bool:
        return self.owners is None or owner in self.owners


# The caller of the request being served. Unset (None) means no key was checked: local use without keys,
# or the stdio MCP server, whose caller is the process that started it.
current: ContextVar[Principal | None] = ContextVar("memret_principal", default=None)


def require_owner(owner: str) -> None:
    p = current.get()
    if p is not None and not p.may_use(owner):
        raise Forbidden(f"key {p.name!r} may not use owner {owner!r}")


def require_admin() -> None:
    p = current.get()
    if p is not None and not p.admin:
        raise Forbidden(f"key {p.name!r} is not an admin key")


def digest(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def new_key() -> tuple[str, str]:
    """(the key to hand out once, the hash to store)."""
    key = PREFIX + secrets.token_urlsafe(32)
    return key, digest(key)


class Keys:
    """The accepted keys, by hash."""

    def __init__(self, entries: list[dict]):
        if not entries:
            raise ValueError("MEMRET_KEYS is empty: give at least one key, or unset it to run without keys")
        self._entries: list[tuple[str, Principal]] = []
        names = set()
        for i, e in enumerate(entries):
            if not isinstance(e, dict):
                raise ValueError(f"MEMRET_KEYS[{i}] is not an object")
            name, h, owners = e.get("name"), e.get("sha256"), e.get("owners")
            if not isinstance(name, str) or not name or name in names:
                raise ValueError(f"MEMRET_KEYS[{i}]: 'name' must be a non-empty string, unique")
            if not isinstance(h, str) or not _HEX64.match(h):
                raise ValueError(f"MEMRET_KEYS[{i}] ({name}): 'sha256' must be 64 lowercase hex characters")
            if not isinstance(owners, list) or not owners or not all(isinstance(o, str) and o for o in owners):
                raise ValueError(f"MEMRET_KEYS[{i}] ({name}): 'owners' must be a non-empty list of owner names, "
                                 f"or [\"*\"]")
            admin = e.get("admin", False)
            if not isinstance(admin, bool):
                raise ValueError(f"MEMRET_KEYS[{i}] ({name}): 'admin' must be true or false")
            names.add(name)
            self._entries.append((h, Principal(name, None if "*" in owners else frozenset(owners), admin)))

    @classmethod
    def from_env(cls, env=None) -> Keys | None:
        raw = (os.environ if env is None else env).get("MEMRET_KEYS", "").strip()
        if not raw:
            return None
        try:
            entries = json.loads(raw)
        except json.JSONDecodeError as err:
            raise ValueError(f"MEMRET_KEYS is not valid JSON: {err}") from None
        if not isinstance(entries, list):
            raise ValueError("MEMRET_KEYS must be a JSON list of keys")
        return cls(entries)

    def check(self, key: str) -> Principal | None:
        """The principal for a presented key, or None. Every entry is compared, whatever matches."""
        presented = digest(key)
        found = None
        for h, principal in self._entries:
            if hmac.compare_digest(presented, h):
                found = principal
        return found

    def __len__(self) -> int:
        return len(self._entries)


def bearer(header: str | None) -> str | None:
    """The key in an `Authorization: Bearer <key>` header, or None."""
    if not header:
        return None
    scheme, _, value = header.partition(" ")
    if scheme.lower() != "bearer":
        return None
    return value.strip() or None


def main() -> None:
    p = argparse.ArgumentParser(description="Make an API key for the memory service.")
    sub = p.add_subparsers(dest="cmd", required=True)
    n = sub.add_parser("new", help="a new key: printed once, with the entry to add to MEMRET_KEYS")
    n.add_argument("--name", required=True, help="who or what uses it, e.g. laptop or claude-code")
    n.add_argument("--owner", action="append", required=True, help="an owner it may use (repeat); * for every owner")
    n.add_argument("--admin", action="store_true", help="may also run backups and model migrations")
    n.add_argument("--into", type=Path, help="add the entry to this JSON list file (created if missing)")
    args = p.parse_args()

    key, h = new_key()
    entry = {"name": args.name, "sha256": h, "owners": args.owner, "admin": args.admin}
    if args.into:
        entries = json.loads(args.into.read_text()) if args.into.exists() else []
        if any(e.get("name") == args.name for e in entries):
            p.error(f"{args.into} already has a key named {args.name!r}")
        entries.append(entry)
        Keys(entries)  # the file stays valid
        args.into.write_text(json.dumps(entries, indent=2) + "\n")
    print("The key, shown this once. Keep it in a password manager or an environment variable;", file=sys.stderr)
    print("never commit it, and never paste it into a chat:", file=sys.stderr)
    print(key)
    print(f"\nIts entry ({'added to ' + str(args.into) if args.into else 'add it to MEMRET_KEYS'}):", file=sys.stderr)
    print(json.dumps(entry), file=sys.stderr)


if __name__ == "__main__":
    main()
