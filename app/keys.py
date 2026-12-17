"""API keys. Only SHA-256 fingerprints are kept, in config/api_keys.json; a key is shown once, when it is made.

The first admin key is made on the owner's computer (control/podctl.py); the pod gets its fingerprint alone, in
ADMIN_KEY_SHA256. It always works, so a lost api_keys.json locks nobody out.
"""
import hashlib
import hmac
import os
import re
import secrets

from . import store

PATH = store.CONFIG / "api_keys.json"


def fingerprint(key):
    return hashlib.sha256(key.encode()).hexdigest()


def check(key):
    """{"name", "admin"} of a valid key, or None."""
    if not key or len(key) > 200:
        return None
    found = fingerprint(key)
    admin = os.environ.get("ADMIN_KEY_SHA256", "").strip().lower()
    if len(admin) == 64 and hmac.compare_digest(found, admin):
        return {"name": "owner", "admin": True}
    for row in store.read_json(PATH, []):
        if hmac.compare_digest(found, row["sha256"]):
            return {"name": row["name"], "admin": bool(row.get("admin"))}
    return None


def listing():
    return [{k: row[k] for k in ("name", "admin", "created")} for row in store.read_json(PATH, [])]


def create(name, admin=False):
    if not isinstance(name, str) or not re.fullmatch(r"[\w .-]{1,60}", name) or name == "owner":
        raise ValueError("invalid name")
    with store.LOCK:
        rows = store.read_json(PATH, [])
        if any(row["name"] == name for row in rows):
            raise ValueError("name already exists")
        key = "mts_" + secrets.token_urlsafe(32)
        rows.append({"name": name, "admin": bool(admin), "sha256": fingerprint(key), "created": store.now()})
        store.write_json(PATH, rows)
    return key


def remove(name):
    with store.LOCK:
        rows = store.read_json(PATH, [])
        kept = [row for row in rows if row["name"] != name]
        if len(kept) == len(rows):
            return False
        store.write_json(PATH, kept)
    return True
