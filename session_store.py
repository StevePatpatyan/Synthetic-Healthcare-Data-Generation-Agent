"""
session_store.py  -  session persistence, sharing, and CSV export
=================================================================
Owns everything about chat sessions so api.py can stay focused on the
model and the LLM loop. Has no dependency on torch or anthropic.

Features
--------
1. Persistence : SESSIONS is loaded from a JSON file on startup and written
                 back (atomically) after every change.
2. Sharing     : a session can have a random share token. Anyone with the
                 token can read the session (and download its CSV) through
                 /shared/{token}, but cannot send messages to it. The
                 editable session_id is never exposed through /shared.
3. CSV export  : every patient record generated in a session, flattened to
                 one row per patient with the conditioning parameters that
                 produced it.

Usage from api.py
----------------------
    from session_store import SESSIONS, save_sessions, get_or_create_session, \
                              short_id, now, build_router
    app.include_router(build_router(FEATURE_COLS))
"""

import csv
import io
import json
import os
import secrets
import threading
import uuid
from datetime import datetime
from typing import Optional

from fastapi import APIRouter, HTTPException
from fastapi.responses import Response

# -- Config --------------------------------------------------------------------
SESSIONS_FILE = os.environ.get("SESSIONS_FILE", "data/sessions.json")
FILE_VERSION  = 1

_LOCK = threading.Lock()

# { session_id: { messages, label, created_at, updated_at, share_token, shared_at } }
SESSIONS: dict = {}


# -- Small helpers -------------------------------------------------------------

def now() -> str:
    return datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")


def short_id(session_id: str) -> str:
    """Last 8 chars of the UUID, upper-case, for easy human reference."""
    return session_id[-8:].upper()


# -- Persistence ---------------------------------------------------------------

def load_sessions() -> dict:
    """Read sessions from disk. Never raises: a missing file gives {}, and a
    corrupt file is moved aside (so it is not overwritten) and gives {}."""
    if not os.path.exists(SESSIONS_FILE):
        return {}
    try:
        with open(SESSIONS_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        sessions = data.get("sessions", {})
        if not isinstance(sessions, dict):
            raise ValueError("'sessions' is not an object")
        return sessions
    except (OSError, ValueError) as e:  # JSONDecodeError is a ValueError
        backup = SESSIONS_FILE + ".corrupt"
        try:
            os.replace(SESSIONS_FILE, backup)
            print(f"[session_store] Could not read {SESSIONS_FILE} ({e}). Moved to {backup}.")
        except OSError:
            print(f"[session_store] Could not read {SESSIONS_FILE} ({e}).")
        return {}


def save_sessions() -> None:
    """Write all sessions to disk atomically (temp file + rename), so a crash
    mid-write can never leave a half-written sessions file."""
    with _LOCK:
        directory = os.path.dirname(SESSIONS_FILE)
        if directory:
            os.makedirs(directory, exist_ok=True)
        tmp = SESSIONS_FILE + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"version": FILE_VERSION, "sessions": SESSIONS}, f)
        os.replace(tmp, SESSIONS_FILE)


def reload_sessions() -> int:
    """Replace the in-memory store with whatever is on disk. Returns the count.
    Mutates SESSIONS in place so existing imports of it stay valid."""
    loaded = load_sessions()
    SESSIONS.clear()
    SESSIONS.update(loaded)
    return len(SESSIONS)


def get_or_create_session(session_id: Optional[str]):
    """Return (session_id, session). Unknown or missing ids create a new one."""
    if session_id and session_id in SESSIONS:
        return session_id, SESSIONS[session_id]
    new_id = str(uuid.uuid4())
    session = {
        "messages":    [],
        "label":       None,
        "created_at":  now(),
        "updated_at":  now(),
        "share_token": None,
        "shared_at":   None,
    }
    SESSIONS[new_id] = session
    return new_id, session

# Load whatever is on disk at import time.
reload_sessions()


# -- CSV export ----------------------------------------------------------------

def extract_batches(messages: list) -> list:
    """Walk a message history and return [(tool_input, patients), ...], one
    entry per successful generate_synthetic_patients call, in order."""
    inputs: dict = {}
    batches = []
    for m in messages:
        content = m.get("content")
        if not isinstance(content, list):
            continue
        for block in content:
            if not isinstance(block, dict):
                continue
            kind = block.get("type")
            if kind == "tool_use" and block.get("name") == "generate_synthetic_patients":
                inputs[block.get("id")] = block.get("input") or {}
            elif kind == "tool_result" and isinstance(block.get("content"), str):
                try:
                    parsed = json.loads(block["content"])
                except ValueError:
                    continue
                if parsed.get("status") == "success" and parsed.get("patients"):
                    batches.append((inputs.get(block.get("tool_use_id"), {}), parsed["patients"]))
    return batches


CONDITION_COLUMNS = ["age", "gender", "careunit", "los_bucket", "ccs_group", "comorbidities"]


def session_to_csv(messages: list, feature_cols: list) -> Optional[str]:
    """Flatten a session to CSV text, or None if it has no generated patients.
    One row per patient: batch, patient, condition columns, labs, synthetic."""
    batches = extract_batches(messages)
    if not batches:
        return None

    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["batch", "patient"] + CONDITION_COLUMNS + list(feature_cols) + ["synthetic"])

    for batch_no, (params, patients) in enumerate(batches, start=1):
        gender = params.get("gender_male")
        gender_txt = "" if gender is None else ("M" if gender else "F")
        flags = params.get("elix_flags") or {}
        comorbidities = ";".join(sorted(k for k, v in flags.items() if v))
        for patient_no, record in enumerate(patients, start=1):
            writer.writerow(
                [batch_no, patient_no,
                 params.get("age", ""), gender_txt,
                 params.get("careunit", ""), params.get("los_bucket", ""),
                 params.get("ccs_group", ""), comorbidities]
                + [record.get(col, "") for col in feature_cols]
                + ["true"]
            )
    return buf.getvalue()


def _csv_response(messages: list, feature_cols: list, filename: str) -> Response:
    text = session_to_csv(messages, feature_cols)
    if text is None:
        raise HTTPException(404, "No generated patient data in this session yet.")
    return Response(
        content=text,
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


# -- Router --------------------------------------------------------------------

def _turns(session: dict) -> int:
    return sum(1 for m in session["messages"]
               if m["role"] == "user" and isinstance(m["content"], str))

def _find_by_token(token: str):
    for session in SESSIONS.values():
        stored = session.get("share_token")
        if stored and secrets.compare_digest(stored, token):
            return session
    return None


def build_router(feature_cols: list) -> APIRouter:
    router = APIRouter()

    def require(session_id: str) -> dict:
        if session_id not in SESSIONS:
            raise HTTPException(404, f"Session '{session_id}' not found.")
        return SESSIONS[session_id]

    def require_shared(token: str) -> dict:
        session = _find_by_token(token)
        if session is None:
            raise HTTPException(404, "This share link is invalid or has been revoked.")
        return session

    # ---- owner endpoints -----------------------------------------------------

    @router.get("/sessions")
    async def list_sessions():
        return {"sessions": [
            {
                "session_id": sid,
                "short_id":   short_id(sid),
                "label":      data.get("label") or "(no label)",
                "created_at": data["created_at"],
                "updated_at": data["updated_at"],
                "turns":      _turns(data),
                "shared":     bool(data.get("share_token")),
            }
            for sid, data in SESSIONS.items()
        ]}

    @router.get("/sessions/{session_id}")
    async def get_session(session_id: str):
        data = require(session_id)
        return {
            "session_id":  session_id,
            "short_id":    short_id(session_id),
            "label":       data.get("label"),
            "created_at":  data["created_at"],
            "updated_at":  data["updated_at"],
            "turns":       _turns(data),
            "share_token": data.get("share_token"),
            "messages":    data["messages"],
        }

    @router.delete("/sessions/{session_id}")
    async def delete_session(session_id: str):
        require(session_id)
        del SESSIONS[session_id]      # also removes its share link
        save_sessions()
        return {"deleted": session_id}

    @router.patch("/sessions/{session_id}/label")
    async def rename_session(session_id: str, label: str):
        require(session_id)["label"] = label
        save_sessions()
        return {"session_id": session_id, "label": label}

    # ---- CSV export ----------------------------------------------------------
    @router.get("/sessions/{session_id}/export.csv")
    async def export_session(session_id: str):
        data = require(session_id)
        return _csv_response(data["messages"], feature_cols,
                             f"session_{short_id(session_id)}.csv")

    # ---- sharing -------------------------------------------------------------

    @router.post("/sessions/{session_id}/share")
    async def share_session(session_id: str):
        """Create a share token (idempotent: returns the existing one if set)."""
        data = require(session_id)
        if not data.get("share_token"):
            data["share_token"] = secrets.token_urlsafe(9)
            data["shared_at"] = now()
            save_sessions()
        return {"share_token": data["share_token"], "shared_at": data["shared_at"]}

    @router.delete("/sessions/{session_id}/share")
    async def unshare_session(session_id: str):
        """Revoke the share link. Old links stop working immediately."""
        data = require(session_id)
        data["share_token"] = None
        data["shared_at"] = None
        save_sessions()
        return {"session_id": session_id, "shared": False}

    @router.get("/shared/{token}")
    async def get_shared(token: str):
        """Read-only view. Deliberately omits session_id: that id is the key
        to the writable session, and sharing must not hand it out."""
        data = require_shared(token)
        return {
            "read_only":  True,
            "label":      data.get("label"),
            "created_at": data["created_at"],
            "updated_at": data["updated_at"],
            "turns":      _turns(data),
            "messages":   data["messages"],
        }

    @router.get("/shared/{token}/export.csv")
    async def export_shared(token: str):
        data = require_shared(token)
        return _csv_response(data["messages"], feature_cols,
                             f"shared_{token[:6]}.csv")

    return router