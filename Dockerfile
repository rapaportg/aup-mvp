FROM python:3.11-slim

WORKDIR /app

# System deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl build-essential libffi-dev \
    && rm -rf /var/lib/apt/lists/*

# Install Python deps
COPY pyproject.toml .
RUN pip install --no-cache-dir -e ".[managed]"

# Copy source
COPY aup/ ./aup/

EXPOSE 8000

CMD ["uvicorn", "aup.interface.api:app", "--host", "0.0.0.0", "--port", "8000"]
