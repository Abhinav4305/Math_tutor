"""Start the server:  python run.py   (reads .env if present)

Why not plain `uvicorn app.main:app`? Uvicorn trusts X-Forwarded-For from
localhost by default, which let a client fake a new IP on every request and
bypass the rate limit (stress-test finding). Here proxy headers are trusted
only when SEEKHO_TRUST_PROXY=1, i.e. when you run behind your own reverse proxy.
"""

import os

import uvicorn

if __name__ == "__main__":
    env_file = ".env" if os.path.exists(".env") else None
    if env_file:  # load before importing the app so settings see the values
        from dotenv import load_dotenv

        load_dotenv(env_file)
    trust = os.environ.get("SEEKHO_TRUST_PROXY") == "1"
    uvicorn.run(
        "app.main:app",
        host=os.environ.get("HOST", "127.0.0.1"),
        port=int(os.environ.get("PORT", "8000")),
        proxy_headers=trust,
        forwarded_allow_ips=os.environ.get("SEEKHO_FORWARDED_ALLOW_IPS", "127.0.0.1") if trust else None,
        timeout_keep_alive=10,
    )
