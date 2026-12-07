"""Browser-test transport: serve the real FastAPI app over stdin/stdout, no TCP."""

import argparse
import base64
from contextlib import contextmanager
import io
import json
from pathlib import Path
import sys
import tempfile
import time

from fastapi.testclient import TestClient

from aac.api import create_app
from aac.auth import AuthService, GoogleOAuth
from aac.local_model import LocalModelProvider, recommend_prompt_version
from aac.service import AacService
from aac.storage import Store


FAKE_CLIENT_ID = "browser-test.apps.googleusercontent.com"


@contextmanager
def fake_google_token_endpoint(_request, timeout):
    """Test only: answer like Google's token endpoint for one fixed account, without any network."""
    claims = {"iss": "https://accounts.google.com", "aud": FAKE_CLIENT_ID, "exp": time.time() + 300,
              "sub": "browser-test-user", "email": "browser@example.com", "email_verified": True, "name": "브라우저"}
    encode = lambda part: base64.urlsafe_b64encode(json.dumps(part).encode()).rstrip(b"=").decode()
    yield io.BytesIO(json.dumps({"id_token": f"{encode({'alg': 'none'})}.{encode(claims)}.test"}).encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-manifest", type=Path)
    parser.add_argument("--fake-google", action="store_true", help="Test only: any callback signs in one fixed account")
    args = parser.parse_args()
    provider = None
    if args.local_manifest:
        config = json.loads(args.local_manifest.read_text(encoding="utf-8"))
        provider = LocalModelProvider(config["model_path"], config.get("adapter_path"),
                                      backend=config.get("backend", "mlx"), device=config.get("device", "auto"),
                                      quantization=config.get("quantization", "none"),
                                      recommend_prompt=recommend_prompt_version(config))
    with tempfile.TemporaryDirectory(prefix="aac-browser-") as directory:
        store = Store(Path(directory) / "browser.sqlite3")
        service = AacService(store, local_provider=provider)
        auth = None
        if args.fake_google:
            oauth = GoogleOAuth(FAKE_CLIENT_ID, "browser-test-secret", "http://localhost:8765/auth/google/callback",
                                transport=fake_google_token_endpoint)
            auth = AuthService(store, oauth)
        # TestClient keeps its own cookie jar, so the session cookie set at the callback persists for the run.
        # Redirects go back to Chromium, which follows them like it would from a real server.
        with TestClient(create_app(service, auth=auth), base_url="http://localhost:8765", follow_redirects=False) as client:
            for line in sys.stdin:
                request = json.loads(line)
                payload = request.get("body", "").encode()
                headers = {k: v for k, v in request.get("headers", {}).items() if k.lower() not in {"host", "content-length"}}
                response = client.request(request["method"], request["path"], content=payload or None, headers=headers)
                output = {"id": request["id"], "status": response.status_code,
                          "headers": [{"name": name, "value": value} for name, value in response.headers.items()],
                          "body": base64.b64encode(response.content).decode()}
                print(json.dumps(output), flush=True)


if __name__ == "__main__":
    main()
