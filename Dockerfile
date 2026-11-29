# syntax=docker/dockerfile:1
# ZeroClash production image (Google Cloud Run / any OCI runtime).
# pyproject.toml pins requires-python = ">=3.11,<3.12".
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# pyproject.toml declares `readme = "README.md"`, so README.md must be present
# in the build context or setuptools metadata generation fails during install.
# No system packages are required: ortools and streamlit ship manylinux cp311
# wheels, and the `tzdata` dependency supplies ZoneInfo("Asia/Karachi") data
# that slim images otherwise lack.
COPY pyproject.toml README.md ./
COPY src/ ./src/
COPY .streamlit/ ./.streamlit/

RUN pip install --no-cache-dir .

# LocalJsonRepository (ZEROCLASH_LOCAL_DB_PATH, see src/zeroclash/config.py)
# writes its JSON store here. /tmp is writable on Cloud Run's in-memory
# filesystem. Storage is ephemeral by design: the app re-seeds the synthetic
# department catalog via initialize_if_empty() on first boot.
ENV ZEROCLASH_LOCAL_DB_PATH=/tmp/zeroclash_data/schedule_db.json

# Run as an unprivileged user; /tmp stays writable for the schedule store.
RUN useradd --create-home --uid 10001 appuser \
    && mkdir -p /tmp/zeroclash_data \
    && chown -R appuser:appuser /app /tmp/zeroclash_data
USER appuser

# Cloud Run injects $PORT (normally 8080); the CMD falls back to 8080 locally.
EXPOSE 8080

CMD ["sh", "-c", "streamlit run src/zeroclash/ui/app.py --server.port=${PORT:-8080} --server.address=0.0.0.0 --server.headless=true --server.enableCORS=false --server.enableXsrfProtection=false"]
