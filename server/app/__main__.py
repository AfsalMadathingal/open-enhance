"""`python -m server.app` -> run the server (OE_HOST / OE_PORT)."""
import uvicorn

from .config import settings


def main() -> None:
    uvicorn.run("server.app.main:app", host=settings.host, port=settings.port, log_level="info")


if __name__ == "__main__":
    main()
