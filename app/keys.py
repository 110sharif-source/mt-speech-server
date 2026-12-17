"""API keys. Only SHA-256 fingerprints are kept, in config/api_keys.json; a key is shown once, when it is made.

The first admin key is made on the owner's computer (control/podctl.py); the pod gets its fingerprint alone, in
ADMIN_KEY_SHA256. It always works, so a lost api_keys.json locks nobody out.

A browser of the website gets no key but a pass (control/podctl.py makes it): who it is for and until when, signed with
that fingerprint, which only the website and the pod know. A pass is never an admin's.
"""
import base64
import hashlib
import hmac
import json
import os
import re
import secrets
import time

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
    if key.startswith("mtp_"):
        return _pass(key[4:], admin)
    if len(admin) == 64 and hmac.compare_digest(found, admin):
        return {"name": "owner", "admin": True}
    for row in store.read_json(PATH, []):
        if hmac.compare_digest(found, row["sha256"]):
            return {"name": row["name"], "admin": bool(row.get("admin"))}
    return None


def _pass(text, secret):
    body, _, signature = text.partition(".")
    if len(secret) != 64 or not hmac.compare_digest(
            hmac.new(secret.encode(), body.encode(), hashlib.sha256).hexdigest(), signature):
        return None
    told = json.loads(base64.urlsafe_b64decode(body))  # Signed, so it is what podctl.py wrote.
    return {"name": told["name"], "admin": False} if told["until"] > time.time() else None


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
