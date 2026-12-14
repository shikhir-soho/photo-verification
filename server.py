"""Deploys the API (api/main.py).

Local:      python3 server.py                  -> http://127.0.0.1:3000
Container:  HOST=0.0.0.0 (set in the Dockerfile), port 3000 (override with PORT).
"""

import os

import uvicorn

from api.main import create_app

if __name__ == "__main__":
    uvicorn.run(create_app(),
                host=os.environ.get("HOST", "127.0.0.1"),
                port=int(os.environ.get("PORT", "3000")),
                workers=1)          # models are loaded in-process; scale with replicas, not workers
