"""Cross-device sync for StressSense through Upstash Redis (REST API).

Set two Streamlit secrets (share.streamlit.io > app > Settings > Secrets):
    UPSTASH_REDIS_REST_URL = "https://<your-db>.upstash.io"
    UPSTASH_REDIS_REST_TOKEN = "<token>"
A person picks a sync name + PIN; the Redis key is a SHA-256 hash of both, so names are never stored.
Without secrets the app keeps working, with data kept only in the browser session."""
import hashlib, json
import requests
import streamlit as st

FIELDS = ("history", "moods", "resets", "ratings", "votes", "hr_rest", "hrv_rest", "alert_at", "chat")
TTL = 60 * 60 * 24 * 365  # keep a profile for a year after its last change


def _cfg():
    try:
        return st.secrets["UPSTASH_REDIS_REST_URL"].rstrip("/"), st.secrets["UPSTASH_REDIS_REST_TOKEN"]
    except Exception:
        return None


def enabled():
    return _cfg() is not None


def _cmd(*args):
    url, token = _cfg()
    r = requests.post(url, headers={"Authorization": f"Bearer {token}"}, json=list(args), timeout=6)
    r.raise_for_status()
    return r.json().get("result")


def key_for(name, pin):
    return "stresssense:v1:" + hashlib.sha256(f"{name.strip().lower()}:{pin}".encode()).hexdigest()


def snapshot(ss):
    return json.dumps({k: ss.get(k) for k in FIELDS if k in ss}, default=str, sort_keys=True)


def load(ss, key):
    raw = _cmd("GET", key)
    if raw:
        for k, v in json.loads(raw).items():
            if k == "chat" and v:
                v = [tuple(m) for m in v]
            ss[k] = v
    ss["_sync_key"], ss["_sync_last"] = key, snapshot(ss)
    return bool(raw)


def save_if_changed(ss):
    """Call once at the end of every run: writes only when something changed."""
    key = ss.get("_sync_key")
    if not key or not enabled():
        return None
    snap = snapshot(ss)
    if snap == ss.get("_sync_last"):
        return False
    _cmd("SET", key, snap, "EX", TTL)
    ss["_sync_last"] = snap
    return True
