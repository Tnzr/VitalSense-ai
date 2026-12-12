"""Asculto web app: Inference-as-a-Service + Educational Interactive.

Run:  uvicorn webapp.app.main:app --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

import base64
import csv
import io
import os
import sys
import tempfile
import time
from contextlib import asynccontextmanager
from datetime import datetime
from typing import List, Optional
from urllib.parse import urlsplit

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

HERE = os.path.dirname(os.path.abspath(__file__))
WEBAPP = os.path.dirname(HERE)

from . import accounts, longitudinal  # noqa: E402
from . import course, game, matrix  # noqa: E402
from . import inference, report  # noqa: E402
from . import llm as llm_mod  # noqa: E402
from . import playback  # noqa: E402
from . import roadmap  # noqa: E402
from .config import DISCLAIMER  # noqa: E402

MAX_UPLOAD_BYTES = int(os.environ.get("ASCULTO_MAX_UPLOAD_MB", os.environ.get("CARDIASENSE_MAX_UPLOAD_MB", "25"))) * 1024 * 1024
MAX_FILES_PER_REQUEST = int(os.environ.get("ASCULTO_MAX_FILES", os.environ.get("CARDIASENSE_MAX_FILES", "32")))
MAX_REQUEST_BYTES = int(os.environ.get("ASCULTO_MAX_REQUEST_MB", os.environ.get("CARDIASENSE_MAX_REQUEST_MB", "100"))) * 1024 * 1024
_CHUNK = 1 << 20


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    inference.get_registry()  # warm-load checkpoint ensembles
    yield


class _RequestSizeLimit:
    """Reject oversized bodies before multipart parsing spools them to disk."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        limit = globals()["MAX_REQUEST_BYTES"]
        length = dict(scope["headers"]).get(b"content-length")
        if length is not None and length.isdigit() and int(length) > limit:
            resp = JSONResponse({"detail": f"request body exceeds {limit // (1024 * 1024)} MB"}, status_code=413)
            return await resp(scope, receive, send)
        received = 0

        async def limited_receive():
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > limit:
                    raise HTTPException(status_code=413, detail="request body too large")
            return message

        await self.app(scope, limited_receive, send)


app = FastAPI(title="Asculto — Inference as a Service", version="0.1.0", lifespan=_lifespan)
app.add_middleware(_RequestSizeLimit)
app.mount("/static", StaticFiles(directory=os.path.join(WEBAPP, "static")), name="static")
templates = Jinja2Templates(directory=os.path.join(WEBAPP, "templates"))
COOKIE_SECURE = os.environ.get("ASCULTO_COOKIE_SECURE", os.environ.get("CARDIASENSE_COOKIE_SECURE", "0")) == "1"
MAX_NOTE = 500


def current_user(request: Request) -> Optional[dict]:
    return accounts.user_for_token(request.cookies.get(accounts.SESSION_COOKIE))


templates.env.globals["current_user"] = current_user
templates.env.globals["exam_sites"] = longitudinal.SITES


def _opts(heads: List[str], explanation: str, figures: str, disclaimer: bool, audio: bool,
          temporal: bool = False, window_s: float = 3.0, hop_s: float = 0.5,
          temporal_mode: str = "single", scales: str = "1,3,15",
          patient_context: str = "", ai_narrative: bool = True,
          separate: str = "auto") -> report.ReportOptions:
    valid = [h for h in heads if h in report.DEFAULT_HEADS] or list(report.DEFAULT_HEADS)
    try:
        scale_list = [max(0.5, min(float(s), 60.0)) for s in str(scales).split(",") if s.strip()]
    except ValueError:
        scale_list = [1.0, 3.0, 15.0]
    if not scale_list:
        scale_list = [1.0, 3.0, 15.0]
    return report.ReportOptions(
        heads=valid,
        explanation=explanation if explanation in ("brief", "standard", "detailed") else "standard",
        figures=figures if figures in ("none", "key", "all") else "all",
        include_disclaimer=disclaimer,
        audio_playback=audio,
        temporal=temporal,
        window_s=max(0.5, min(float(window_s or 3.0), 10.0)),
        hop_s=max(0.1, min(float(hop_s or 0.5), 5.0)),
        temporal_mode=temporal_mode if temporal_mode in ("single", "multiscale") else "single",
        scales=scale_list,
        patient_context=patient_context,
        separate=separate if separate in ("auto", "always", "off") else "auto",
        ai_narrative=ai_narrative,
    )




def _check_file_count(files: List[UploadFile]) -> None:
    if len(files) > MAX_FILES_PER_REQUEST:
        raise HTTPException(status_code=413, detail=f"at most {MAX_FILES_PER_REQUEST} files per request")


def _display_name(upload: UploadFile) -> str:
    return os.path.basename((upload.filename or "").replace("\\", "/")) or "clip.wav"


def _save_upload(upload: UploadFile) -> str:
    """Stream an upload to a temp file, rejecting anything over MAX_UPLOAD_BYTES."""
    suffix = os.path.splitext(os.path.basename(upload.filename or "clip.wav"))[1].lower()
    if not suffix or len(suffix) > 6 or not suffix[1:].isalnum():
        suffix = ".wav"
    fd, path = tempfile.mkstemp(suffix=suffix)
    written = 0
    try:
        with os.fdopen(fd, "wb") as f:
            while chunk := upload.file.read(_CHUNK):
                written += len(chunk)
                if written > MAX_UPLOAD_BYTES:
                    raise ValueError(f"file exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MB upload limit")
                f.write(chunk)
    except BaseException:
        os.remove(path)
        raise
    return path


def _audio_data_uri(path: str) -> Optional[str]:
    """Browser-playable WAV data URI (4 kHz source clips decode as silence in
    some browsers, so re-encode via `playback.to_playback`)."""
    try:
        import io

        import soundfile as sf

        data, sr = sf.read(path, dtype="float32", always_2d=True)
        buf = io.BytesIO()
        sf.write(buf, playback.to_playback(data[:, 0], sr), playback.PLAYBACK_SR, format="WAV", subtype="PCM_16")
        return "data:audio/wav;base64," + base64.b64encode(buf.getvalue()).decode()
    except Exception:
        return None


@app.get("/health")
def health() -> JSONResponse:
    reg = inference.get_registry()
    return JSONResponse({
        "status": "ok",
        "backend": os.environ.get("ASCULTO_BACKEND", os.environ.get("CARDIASENSE_BACKEND", "torch")),
        "device": str(reg.device),
        "loaded_heads": reg.available(),
        "errors": reg.errors,
        "data_dir": os.path.basename(inference.config.DATA_DIR),
    })


@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    reg = inference.get_registry()
    return templates.TemplateResponse(request, "index.html", {
        "heads": [h for h in inference.config.model_registry()],
        "loaded": reg.available(),
        "errors": reg.errors,
        "disclaimer": DISCLAIMER,
        "domains": game.DOMAINS,
        "examples": course.landing_examples(),
        "knowledge": course.knowledge,
        "audio_url": course.audio_url,
    })


@app.post("/analyze", response_class=HTMLResponse)
async def analyze(
    request: Request,
    files: List[UploadFile] = File(...),
    heads: List[str] = Form(default=[]),
    explanation: str = Form("standard"),
    figures: str = Form("all"),
    include_disclaimer: bool = Form(True),
    audio_playback: bool = Form(True),
    temporal: bool = Form(False),
    window_s: float = Form(3.0),
    hop_s: float = Form(0.5),
    temporal_mode: str = Form("single"),
    scales: str = Form("1,3,15"),
    patient_context: str = Form(""),
    ai_narrative: bool = Form(True),
    separate: str = Form("auto"),
    save_exam: bool = Form(False),
    site: str = Form(""),
    recorded_at: str = Form(""),
    note: str = Form(""),
):
    _check_file_count(files)
    user = current_user(request) if save_exam else None
    opts = _opts(heads, explanation, figures, include_disclaimer, audio_playback, temporal, window_s, hop_s,
                 temporal_mode, scales, patient_context, ai_narrative, separate)
    results = []
    for up in files:
        path = None
        try:
            path = _save_upload(up)
            rep = report.analyze_file(path, opts)
            rep["filename"] = _display_name(up)
            rep["audio_uri"] = _audio_data_uri(path) if audio_playback and len(files) == 1 else None
            rep["size_bytes"] = os.path.getsize(path)
            if user:
                _save_exam(user, rep, site, recorded_at, note)
            results.append(rep)
        except Exception as e:  # pragma: no cover - user-facing error
            results.append({"filename": _display_name(up), "error": f"{type(e).__name__}: {e}"})
        finally:
            if path:
                try:
                    os.remove(path)
                except OSError:
                    pass

    if len(results) == 1:
        return templates.TemplateResponse(request, "report.html", {
            "report": results[0], "disclaimer": DISCLAIMER,
        })
    rows = [report.batch_row(r) for r in results if "error" not in r]
    errors = [r for r in results if "error" in r]
    return templates.TemplateResponse(request, "batch.html", {
        "rows": rows, "errors": errors, "n": len(results),
        "disclaimer": DISCLAIMER,
    })


@app.post("/api/analyze")
async def api_analyze(
    request: Request,
    files: List[UploadFile] = File(...),
    heads: str = Form(""),
    explanation: str = Form("standard"),
    figures: str = Form("all"),
    temporal: bool = Form(False),
    window_s: float = Form(3.0),
    hop_s: float = Form(0.5),
    temporal_mode: str = Form("single"),
    scales: str = Form("1,3,15"),
    patient_context: str = Form(""),
    ai_narrative: bool = Form(True),
    separate: str = Form("auto"),
    save_exam: bool = Form(False),
    site: str = Form(""),
    recorded_at: str = Form(""),
    note: str = Form(""),
):
    """Programmatic Inference-as-a-Service endpoint (JSON)."""
    _check_file_count(files)
    user = current_user(request) if save_exam else None
    if save_exam and not user:
        raise HTTPException(401, "Sign in to save exams.")
    opts = _opts([h for h in heads.split(",") if h], explanation, figures, True, False,
                 temporal, window_s, hop_s, temporal_mode, scales, patient_context, ai_narrative, separate)
    out = []
    for up in files:
        path = None
        try:
            path = _save_upload(up)
            rep = report.analyze_file(path, opts)
            rep["filename"] = _display_name(up)
            if user:
                _save_exam(user, rep, site, recorded_at, note)
            out.append(rep)
        except Exception as e:
            out.append({"filename": _display_name(up), "error": f"{type(e).__name__}: {e}"})
        finally:
            if path:
                try:
                    os.remove(path)
                except OSError:
                    pass
    return JSONResponse({"count": len(out), "results": out})


@app.post("/api/llm/report")
async def api_llm_report(payload: dict) -> JSONResponse:
    """Personalize an auscultation report from findings + patient context and
    optional conversation history. Returns the same structured narrative shape
    whether the LLM is configured or the offline synthesizer is used."""
    findings = payload.get("findings") or []
    ctx = str(payload.get("patient_context") or "")
    history = payload.get("history") or []
    return JSONResponse(llm_mod.generate_narrative(findings, ctx, history))


@app.get("/game", response_class=HTMLResponse)
def game_page(request: Request):
    return templates.TemplateResponse(request, "game.html", {
        "domains": game.DOMAINS, "disclaimer": DISCLAIMER,
    })


@app.get("/api/game/round")
def game_round(domain: str = "heart_types") -> JSONResponse:
    try:
        return JSONResponse(game.new_round(domain))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/game/answer")
async def game_answer(payload: dict) -> JSONResponse:
    rid = payload.get("round_id")
    answer = payload.get("answer")
    if not rid or answer is None:
        raise HTTPException(status_code=400, detail="round_id and answer are required")
    return JSONResponse(game.grade(rid, answer))


@app.get("/game/audio/{sample_id}")
def game_audio(sample_id: str, task: str = "heart", scheme: str = "10class"):
    """Dataset clip re-encoded for browser playback (4 kHz WAVs decode as
    silence in HTML5 `<audio>`; see `webapp.app.playback`)."""
    path = game.resolve_audio_path(sample_id, task, scheme)
    if not path:
        raise HTTPException(status_code=404, detail="clip not found")
    return Response(content=playback.playback_bytes_for(path), media_type="audio/wav")


# ------------------------------------------------------------ sound matrix
@app.get("/matrix", response_class=HTMLResponse)
def matrix_page(request: Request):
    return templates.TemplateResponse(request, "matrix.html", {
        "domains": matrix.tiles(), "disclaimer": DISCLAIMER, "audio_url": course.audio_url,
    })


@app.get("/api/matrix/mel/{sample_id}")
def matrix_mel(sample_id: str, task: str = "heart", scheme: str = "10class") -> JSONResponse:
    payload = matrix.mel_for(sample_id, task, scheme)
    if payload is None:
        raise HTTPException(status_code=404, detail="clip not found")
    return JSONResponse(payload)


# ------------------------------------------------------------ training course
@app.get("/course", response_class=HTMLResponse)
def course_home(request: Request):
    return templates.TemplateResponse(request, "course.html", {
        "modules": course.MODULES, "disclaimer": DISCLAIMER,
    })


@app.get("/course/{module_id}", response_class=HTMLResponse)
def course_module(request: Request, module_id: str):
    mod = course.by_id(module_id)
    if not mod:
        raise HTTPException(status_code=404, detail="module not found")
    domain = dict(game.DOMAINS.get(mod.practice_domain, {}))
    if mod.practice_domain:
        domain["key"] = mod.practice_domain
    return templates.TemplateResponse(request, "course_module.html", {
        "module": mod,
        "modules": course.MODULES,
        "module_index": next((i for i, m in enumerate(course.MODULES) if m.id == module_id), 0),
        "practice_domain": domain,
        "disclaimer": DISCLAIMER,
        "knowledge": course.knowledge,
        "audio_url": course.audio_url,
    })


@app.post("/api/course/quiz")
async def course_quiz(payload: dict) -> JSONResponse:
    module_id = payload.get("module_id")
    answers = payload.get("answers") or []
    return JSONResponse(course.grade_quiz(module_id, answers))


@app.get("/demo/report", response_class=HTMLResponse)
def demo_report(request: Request, sample_id: str = "", task: str = "sound", scheme: str = "binary",
                heads: str = "", temporal_mode: str = "multiscale", explanation: str = "detailed",
                figures: str = "all"):
    """Render a full report for a built-in dataset clip (shareable + screenshot-friendly)."""
    if not sample_id:
        manifest = game._manifest(task, scheme)
        sample_id = str(manifest.iloc[0]["sample_id"])
    path = game.resolve_audio_path(sample_id, task, scheme)
    if not path:
        raise HTTPException(status_code=404, detail=f"sample {sample_id} not found for {task}/{scheme}")
    opts = _opts([h for h in heads.split(",") if h] or list(report.DEFAULT_HEADS),
                 explanation, figures, True, True, True, 3.0, 0.5, temporal_mode, "1,3,15")
    rep = report.analyze_file(path, opts)
    rep["audio_uri"] = _audio_data_uri(path)
    rep["demo"] = {"sample_id": sample_id, "task": task, "scheme": scheme}
    return templates.TemplateResponse(request, "report.html", {"report": rep, "disclaimer": DISCLAIMER})


@app.get("/demo/batch", response_class=HTMLResponse)
def demo_batch(request: Request, n: int = 4):
    """Render a batch table over a few built-in dataset clips."""
    opts = _opts(list(report.DEFAULT_HEADS), "standard", "all", True, False, False)
    picks = [("sound", "binary"), ("heart", "binary"), ("lung", "binary"), ("heart", "10class"), ("lung", "6class")]
    results = []
    for task, scheme in picks[: max(1, min(n, len(picks)))]:
        manifest = game._manifest(task, scheme)
        sid = str(manifest.iloc[0]["sample_id"])
        path = game.resolve_audio_path(sid, task, scheme)
        if path:
            results.append(report.analyze_file(path, opts))
    rows = [report.batch_row(r) for r in results]
    return templates.TemplateResponse(request, "batch.html", {
        "rows": rows, "errors": [], "n": len(rows), "disclaimer": DISCLAIMER,
    })


# ---------------------------------------------------------------------------
# Accounts and saved exams
# ---------------------------------------------------------------------------
def _recorded_at(value: str) -> str:
    try:
        return datetime.fromisoformat(value.strip()).replace(tzinfo=None).isoformat(timespec="minutes")
    except (AttributeError, ValueError):
        return datetime.now().isoformat(timespec="minutes")


def _save_exam(user: dict, rep: dict, site: str, recorded_at: str, note: str) -> None:
    rep["saved_exam_id"] = accounts.add_exam(
        user["id"], _recorded_at(recorded_at), site if site in longitudinal.SITE_KEYS else "",
        (note or "").strip()[:MAX_NOTE], rep.get("filename", ""), longitudinal.exam_from_report(rep))


LOGIN_WINDOW_S = 15 * 60
LOGIN_MAX_FAILS = {"email": 10, "ip": 50}
_failed_logins: dict = {}


def _login_keys(request: Request, email: str) -> List[str]:
    return [f"email:{accounts.normalize_email(email)}", f"ip:{request.client.host if request.client else ''}"]


LOGIN_PRUNE_AT = 1000


def _prune_failed_logins(now: float) -> None:
    for k in [k for k, ts in _failed_logins.items() if not ts or now - ts[-1] >= LOGIN_WINDOW_S]:
        del _failed_logins[k]


def _login_blocked(keys: List[str]) -> bool:
    now = time.time()
    if len(_failed_logins) > LOGIN_PRUNE_AT:
        _prune_failed_logins(now)
    blocked = False
    for k in keys:
        recent = [t for t in _failed_logins.get(k, []) if now - t < LOGIN_WINDOW_S]
        if recent:
            _failed_logins[k] = recent
        else:
            _failed_logins.pop(k, None)
        blocked = blocked or len(recent) >= LOGIN_MAX_FAILS[k.split(":", 1)[0]]
    return blocked


def _check_same_origin(request: Request) -> None:
    """Reject cross-site form posts (login CSRF, forced logout/deletion)."""
    src = request.headers.get("origin") or request.headers.get("referer")
    if src and urlsplit(src).netloc != request.headers.get("host", request.url.netloc):
        raise HTTPException(403, "Cross-site request rejected.")


def _safe_next(target: str) -> str:
    return target if target.startswith("/") and not target.startswith("//") and "\\" not in target else "/exams"


def _auth_page(request: Request, mode: str, next_url: str, error: Optional[str] = None,
               email: str = "", status: int = 200):
    return templates.TemplateResponse(request, "auth.html", {
        "mode": mode, "next": _safe_next(next_url), "error": error, "email": email, "disclaimer": DISCLAIMER,
    }, status_code=status)


def _signed_in(user_id: int, next_url: str) -> RedirectResponse:
    resp = RedirectResponse(_safe_next(next_url), status_code=303)
    resp.set_cookie(accounts.SESSION_COOKIE, accounts.new_session(user_id), max_age=accounts.SESSION_TTL_S,
                    httponly=True, samesite="lax", secure=COOKIE_SECURE)
    return resp


def _require_page_user(request: Request):
    user = current_user(request)
    if user is None:
        return None, RedirectResponse(f"/login?next={request.url.path}", status_code=303)
    return user, None


@app.get("/login", response_class=HTMLResponse)
def login_page(request: Request, next: str = "/exams"):
    return _auth_page(request, "login", next)


@app.get("/register", response_class=HTMLResponse)
def register_page(request: Request, next: str = "/exams"):
    return _auth_page(request, "register", next)


@app.post("/login")
async def login(request: Request, email: str = Form(""), password: str = Form(""), next: str = Form("/exams")):
    _check_same_origin(request)
    keys = _login_keys(request, email)
    if _login_blocked(keys):
        return _auth_page(request, "login", next, "Too many failed attempts. Try again in 15 minutes.", email, 429)
    user_id = accounts.authenticate(email, password)
    if user_id is None:
        for k in keys:
            _failed_logins.setdefault(k, []).append(time.time())
        return _auth_page(request, "login", next, "Email or password is incorrect.", email, 401)
    _failed_logins.pop(keys[0], None)
    return _signed_in(user_id, next)


@app.post("/register")
async def register(request: Request, email: str = Form(""), password: str = Form(""), next: str = Form("/exams")):
    _check_same_origin(request)
    try:
        user_id = accounts.create_user(email, password)
    except ValueError as e:
        return _auth_page(request, "register", next, str(e), email, 400)
    return _signed_in(user_id, next)


@app.post("/logout")
async def logout(request: Request):
    _check_same_origin(request)
    accounts.end_session(request.cookies.get(accounts.SESSION_COOKIE))
    resp = RedirectResponse("/", status_code=303)
    resp.delete_cookie(accounts.SESSION_COOKIE)
    return resp


@app.get("/exams", response_class=HTMLResponse)
def exams_page(request: Request, error: str = ""):
    user, redirect = _require_page_user(request)
    if redirect:
        return redirect
    return templates.TemplateResponse(request, "exams.html", {
        "summary": longitudinal.summarize(accounts.list_exams(user["id"])),
        "site_labels": dict(longitudinal.SITES), "user": user, "error": error, "disclaimer": DISCLAIMER,
    })


@app.get("/api/exams")
def api_exams(request: Request) -> JSONResponse:
    user = current_user(request)
    if user is None:
        raise HTTPException(401, "Sign in required.")
    return JSONResponse(longitudinal.summarize(accounts.list_exams(user["id"])))


@app.get("/exams/export.csv")
def exams_csv(request: Request):
    user, redirect = _require_page_user(request)
    if redirect:
        return redirect
    rows = longitudinal.summarize(accounts.list_exams(user["id"]))["rows"]
    buf = io.StringIO()
    if rows:
        writer = csv.DictWriter(buf, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return Response(buf.getvalue(), media_type="text/csv",
                    headers={"Content-Disposition": 'attachment; filename="asculto_exams.csv"'})


@app.post("/exams/{exam_id}/delete")
async def delete_exam(request: Request, exam_id: int):
    _check_same_origin(request)
    user, redirect = _require_page_user(request)
    if redirect:
        return redirect
    accounts.delete_exam(user["id"], exam_id)
    return RedirectResponse("/exams", status_code=303)


@app.post("/account/delete")
async def delete_account(request: Request, password: str = Form("")):
    _check_same_origin(request)
    user, redirect = _require_page_user(request)
    if redirect:
        return redirect
    if accounts.authenticate(user["email"], password) != user["id"]:
        return RedirectResponse("/exams?error=password", status_code=303)
    accounts.delete_user(user["id"])
    resp = RedirectResponse("/", status_code=303)
    resp.delete_cookie(accounts.SESSION_COOKIE)
    return resp


@app.get("/roadmap", response_class=HTMLResponse)
def roadmap_page(request: Request):
    user = current_user(request)
    graph = _json_safe(roadmap.build())
    return templates.TemplateResponse(request, "roadmap.html", {
        "graph": graph, "can_edit": roadmap.can_edit(user), "user": user,
        "editor_key": roadmap.editor_key(user) if user else "",
        "activity_types": roadmap.ACTIVITY_TYPES, "disclaimer": DISCLAIMER,
    })


@app.get("/api/roadmap")
def api_roadmap() -> JSONResponse:
    return JSONResponse(_json_safe(roadmap.build()))


@app.get("/api/roadmap/readiness")
def api_roadmap_readiness() -> JSONResponse:
    return JSONResponse(roadmap.build()["readiness"])


@app.get("/api/roadmap/sentinel")
def api_roadmap_sentinel() -> JSONResponse:
    return JSONResponse(roadmap.build()["sentinel"])


@app.get("/api/roadmap/activity")
def api_roadmap_activity(request: Request, type: str = "", node: str = "", actor: str = "", q: str = "",
                         limit: int = 100) -> JSONResponse:
    if current_user(request) is None:
        raise HTTPException(401, "Sign in required.")
    return JSONResponse(roadmap.list_activity(limit=limit, type_=type, node=node, actor=actor, q=q))


@app.post("/api/roadmap/activity")
async def api_roadmap_activity_post(request: Request) -> JSONResponse:
    _check_same_origin(request)
    user = current_user(request)
    if user is None:
        raise HTTPException(401, "Sign in required.")
    if not roadmap.can_edit(user):
        raise HTTPException(403, "Your account is not a roadmap editor (ASCULTO_ROADMAP_EDITORS).")
    try:
        body = await request.json()
    except ValueError:
        raise HTTPException(400, "Body must be JSON.")
    if not isinstance(body, dict):
        raise HTTPException(400, "Body must be a JSON object.")
    known = {n["id"] for n in roadmap.build()["nodes"]}
    try:
        entry = roadmap.append_activity(user["email"], str(body.get("type", "")), str(body.get("text", "")),
                                        str(body.get("node", "")), body.get("details"), known_nodes=known)
    except ValueError as e:
        raise HTTPException(400, str(e))
    return JSONResponse(entry, status_code=201)


def _json_safe(obj):
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_safe(v) for v in obj]
    if hasattr(obj, "isoformat"):
        return obj.isoformat()
    return obj
