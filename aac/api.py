"""FastAPI HTTP layer: request models, security middleware, and error mapping."""

from contextlib import asynccontextmanager
import logging
import re
from typing import Optional

from fastapi import Cookie, Depends, FastAPI, Header, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from pydantic import BaseModel, StrictBool, StrictInt, StrictStr
from starlette.exceptions import HTTPException as StarletteHTTPException

from .auth import SESSION_DAYS, AuthService, LoginFailed, LoginUnavailable
from .config import ROOT
from .storage import MessageNotFound, ProfileNotFound


MAX_BODY_BYTES = 20000
SESSION_COOKIE = "aac_session"
STATE_COOKIE = "aac_oauth_state"
CALLBACK_PATH = "/auth/google/callback"

APP_CSP = (
    "default-src 'self'; script-src 'self'; style-src 'self'; "
    "img-src 'self' data:; connect-src 'self'; "
    "frame-ancestors 'none'; base-uri 'none'; form-action 'self'"
)

# Swagger UI loads its bundle from jsDelivr.
DOCS_CSP = (
    "default-src 'self'; "
    "script-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; "
    "style-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; "
    "img-src 'self' data: https://fastapi.tiangolo.com; "
    "connect-src 'self'; frame-ancestors 'none'; base-uri 'none'"
)

DOCS_PATHS = {
    "/docs",
    "/redoc",
    "/docs/oauth2-redirect"
}

BAD_REQUEST = "요청 내용을 확인해 주세요. 그림 선택이나 입력값이 올바르지 않아요."
NOT_FOUND = "요청한 주소를 찾을 수 없어요."
SERVER_ERROR = "저장 또는 연결에 문제가 있어요. 잠시 후 다시 시도해 주세요."

STATIC_ASSETS = {
    "/": ("index.html", "text/html"),
    "/app.js": ("app.js", "text/javascript"),
    "/style.css": ("style.css", "text/css"),
    "/favicon.svg": ("favicon.svg", "image/svg+xml")
}

SYMBOL_DIR = ROOT / "web" / "assets" / "symbols"

# Strict whitelist: no traversal or files outside the symbol folder.
SYMBOL_NAME = re.compile(r"[A-Za-z0-9_,!() .+\-]+\.svg")


class ProfileCreate(BaseModel):
    name: StrictStr = "나"


class ProfileUpdate(BaseModel):
    name: StrictStr
    cloud_enabled: StrictBool = False


class RecommendRequest(BaseModel):
    selected: list[StrictStr] = []
    excluded: list[StrictStr] = []
    category: Optional[StrictStr] = None
    # True when the category was carried over from an intent tile rather than chosen by the user.
    soft_category: StrictBool = False
    context: StrictStr = "any"


class SentenceRequest(BaseModel):
    selected: list[StrictStr]
    context: StrictStr = "any"


class HistoryDelete(BaseModel):
    id: StrictStr


class ConfirmRequest(BaseModel):
    id: StrictStr
    selected: list[StrictStr]
    sentence: StrictStr
    mode: StrictStr = "adaptive"
    context: StrictStr = "any"
    selection_count: StrictInt
    elapsed_ms: StrictInt
    cards_seen: Optional[StrictInt] = None


class FavoriteRequest(BaseModel):
    symbol_id: StrictStr


def error(status, message):
    return JSONResponse(
        {"error": message},
        status_code=status
    )


def create_app(
    service,
    port=8765,
    allowed_hosts=(),
    allowed_origins=(),
    auth=None,
    secure_cookies=False
):
    auth = auth or AuthService(service.store)

    @asynccontextmanager
    async def lifespan(_app):
        if service.local_provider:
            service.local_provider.preload()

        yield

        if service.local_provider:
            service.local_provider.close()

    app = FastAPI(
        title="Adaptive AAC API",
        version="0.2.0",
        lifespan=lifespan
    )

    hosts = {
        f"localhost:{port}",
        f"127.0.0.1:{port}",
        *allowed_hosts
    }

    origins = frozenset(allowed_origins)

    # Security middleware

    @app.middleware("http")
    async def guard(request: Request, call_next):
        response = await _guarded(request, call_next)

        csp = (
            DOCS_CSP
            if request.url.path in DOCS_PATHS
            else APP_CSP
        )

        response.headers.update({
            "Cache-Control": "no-store",
            "X-Content-Type-Options": "nosniff",
            "Referrer-Policy": "no-referrer",
            "Content-Security-Policy": csp
        })

        return response

    async def _guarded(request, call_next):
        host = request.headers.get("host", "")

        if host not in hosts:
            return error(
                403,
                "로컬 주소로 접속해 주세요."
            )

        origin = request.headers.get("origin")

        if (
            origin
            and origin != f"http://{host}"
            and origin not in origins
        ):
            return error(
                403,
                "다른 사이트의 요청은 허용하지 않아요."
            )

        if request.method == "POST":
            content_type = (
                request.headers
                .get("content-type", "")
                .split(";")[0]
                .strip()
            )

            if content_type != "application/json":
                return error(
                    415,
                    "JSON 형식으로 요청해 주세요."
                )

            try:
                length = int(
                    request.headers.get("content-length", "0")
                )
            except ValueError:
                length = 0

            if not 0 < length <= MAX_BODY_BYTES:
                return error(
                    413,
                    "요청 크기를 확인해 주세요."
                )

        try:
            return await call_next(request)

        except Exception:
            logging.exception("AAC request failed")
            return error(500, SERVER_ERROR)

    # Error handlers

    @app.exception_handler(RequestValidationError)
    async def invalid_request(_request, _exc):
        return error(400, BAD_REQUEST)

    @app.exception_handler(ValueError)
    async def invalid_value(_request, _exc):
        return error(400, BAD_REQUEST)

    @app.exception_handler(ProfileNotFound)
    async def missing_profile(_request, exc):
        return error(401, str(exc))

    @app.exception_handler(MessageNotFound)
    async def missing_message(_request, exc):
        return error(404, str(exc))

    @app.exception_handler(LoginUnavailable)
    async def login_unavailable(_request, _exc):
        return error(
            503,
            "구글 로그인이 아직 설정되지 않았어요."
        )

    @app.exception_handler(StarletteHTTPException)
    async def http_error(_request, exc):
        if exc.status_code in (404, 405):
            return error(404, NOT_FOUND)

        return error(exc.status_code, BAD_REQUEST)

    # Authentication helpers

    def profile_id(
        x_profile_id: str = Header(default=""),
        aac_session: str = Cookie(default="")
    ):
        return auth.resolve_profile_id(
            aac_session,
            x_profile_id
        )

    def cookie(response, name, value, max_age, path="/"):
        response.set_cookie(
            name,
            value,
            max_age=max_age,
            path=path,
            httponly=True,
            secure=secure_cookies,
            samesite="lax"
        )

    # Authentication APIs

    @app.post("/api/auth/google/start", tags=["auth"])
    def google_start(
        x_profile_id: str = Header(default="")
    ):
        """Begin Google sign-in."""

        url, state = auth.start_google(x_profile_id)

        response = JSONResponse({
            "url": url
        })

        cookie(
            response,
            STATE_COOKIE,
            state,
            600,
            CALLBACK_PATH
        )

        return response

    @app.get(CALLBACK_PATH, tags=["auth"])
    def google_callback(
        code: str = "",
        state: str = "",
        aac_oauth_state: str = Cookie(default="")
    ):
        """Complete Google sign-in and set the session cookie."""

        try:
            token = auth.complete_google(
                code,
                state,
                aac_oauth_state
            )

        except (LoginFailed, OSError, ValueError) as exc:
            logging.warning(
                "Google login failed: %s",
                type(exc).__name__
            )

            response = RedirectResponse(
                "/?login=failed",
                status_code=303
            )

        else:
            response = RedirectResponse(
                "/?login=success",
                status_code=303
            )

            cookie(
                response,
                SESSION_COOKIE,
                token,
                SESSION_DAYS * 86400
            )

        response.delete_cookie(
            STATE_COOKIE,
            path=CALLBACK_PATH
        )

        return response

    @app.get("/api/auth/me", tags=["auth"])
    def me(
        aac_session: str = Cookie(default="")
    ):
        return auth.me(aac_session)

    @app.post("/api/auth/logout", tags=["auth"])
    def logout(
        aac_session: str = Cookie(default="")
    ):
        response = JSONResponse(
            auth.logout(aac_session)
        )

        response.delete_cookie(
            SESSION_COOKIE,
            path="/"
        )

        return response

    # Bootstrap API

    @app.get("/api/bootstrap", tags=["app"])
    def bootstrap():
        return {
            **service.bootstrap(),
            "google_login_available": auth.google_available
        }

    # Profile APIs

    @app.post("/api/profiles", tags=["profile"])
    def create_profile(body: ProfileCreate):
        return service.create_profile(body.name)

    @app.get("/api/profile", tags=["profile"])
    def read_profile(
        pid: str = Depends(profile_id)
    ):
        return service.profile(pid)

    @app.post("/api/profile", tags=["profile"])
    def update_profile(
        body: ProfileUpdate,
        pid: str = Depends(profile_id)
    ):
        return service.update_profile(
            pid,
            body.name,
            body.cloud_enabled
        )

    # History APIs

    @app.get("/api/history", tags=["history"])
    def history(before: Optional[str] = None, limit: int = 100, pid: str = Depends(profile_id)):
        """Newest first. Pass the previous page's `next_before` as `before` to load older messages."""
        return service.history(pid, before, limit)

    @app.post("/api/history/delete", tags=["history"])
    def delete_message(body: HistoryDelete, pid: str = Depends(profile_id)):
        """Delete one confirmed message; usage weights are recomputed without it."""
        return service.delete_message(pid, body.id)

    @app.get("/api/mypage", tags=["mypage"])
    def mypage(period: str = "week", aac_session: str = Cookie(default="")):
        """Signed-in only. Summary, activity per day or month, symbol ranking, frequent pairs, personalization."""
        user, pid = auth.require_account(aac_session)
        return {"user": user, **service.mypage(pid, period)}

    @app.post("/api/history/clear", tags=["history"])
    def clear_history(
        pid: str = Depends(profile_id)
    ):
        return service.clear_history(pid)

    @app.get("/api/export", tags=["history"])
    def export(
        pid: str = Depends(profile_id)
    ):
        return service.export(pid)

    # Favorites APIs

    @app.get("/api/favorites", tags=["favorites"])
    def get_favorites(
        pid: str = Depends(profile_id)
    ):
        """Return the current profile's favorite symbols."""

        return service.get_favorites(pid)

    @app.post("/api/favorites/add", tags=["favorites"])
    def add_favorite(
        body: FavoriteRequest,
        pid: str = Depends(profile_id)
    ):
        """Add a symbol to the current profile's favorites."""

        return service.add_favorite(
            pid,
            body.symbol_id
        )

    @app.post("/api/favorites/remove", tags=["favorites"])
    def remove_favorite(
        body: FavoriteRequest,
        pid: str = Depends(profile_id)
    ):
        """Remove a symbol from the current profile's favorites."""

        return service.remove_favorite(
            pid,
            body.symbol_id
        )

    # History-based sentence recommendations

    @app.get(
        "/api/recommended-sentences",
        tags=["communication"]
    )
    def recommended_sentences(
        pid: str = Depends(profile_id)
    ):
        """Return frequently confirmed symbol combinations."""

        return service.recommended_sentences(pid)

    # Communication APIs

    @app.post("/api/recommend", tags=["communication"])
    def recommend(
        body: RecommendRequest,
        pid: str = Depends(profile_id)
    ):
        return service.recommend(
            pid,
            body.selected,
            body.category,
            body.context,
            body.excluded,
            body.soft_category
        )

    @app.post("/api/sentence", tags=["communication"])
    def sentence(
        body: SentenceRequest,
        pid: str = Depends(profile_id)
    ):
        return service.sentence(
            pid,
            body.selected,
            body.context
        )

    @app.post("/api/confirm", tags=["communication"])
    def confirm(
        body: ConfirmRequest,
        pid: str = Depends(profile_id)
    ):
        return service.confirm(
            pid,
            body.id,
            body.selected,
            body.sentence,
            body.mode,
            body.context,
            body.selection_count,
            body.elapsed_ms,
            cards_seen=body.cards_seen
        )

    # Symbol assets

    @app.get("/symbols/{name}", include_in_schema=False)
    def symbol(name: str):
        path = SYMBOL_DIR / name

        if (
            not SYMBOL_NAME.fullmatch(name)
            or not path.is_file()
        ):
            raise StarletteHTTPException(404)

        return FileResponse(
            path,
            media_type="image/svg+xml"
        )

    # Static frontend assets

    for path, (filename, mime) in STATIC_ASSETS.items():
        app.add_api_route(
            path,
            _asset(filename, mime),
            methods=["GET"],
            include_in_schema=False
        )

    return app


def _asset(filename, mime):
    def serve():
        return FileResponse(
            ROOT / "web" / filename,
            media_type=mime + "; charset=utf-8"
        )

    return serve