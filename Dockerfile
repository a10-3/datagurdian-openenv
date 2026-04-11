FROM python:3.11-slim

# HF Spaces requires non-root user 1000
RUN useradd -m -u 1000 user
USER user
ENV PATH="/home/user/.local/bin:$PATH"

WORKDIR /app

# Install dependencies
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy all source files
COPY --chown=user . .

# Health check matching reference project pattern
HEALTHCHECK --interval=30s --timeout=3s --start-period=5s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:7860/health')"

EXPOSE 7860

# Run via main.py entry point
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "7860"]
