# The dashboard only. Models are trained and the agent runs outside this image.
FROM python:3.12-slim
RUN pip install --no-cache-dir uv==0.13.9
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-default-groups --no-cache
RUN useradd app
COPY --chown=app fraud fraud
COPY --chown=app agent agent
COPY --chown=app .streamlit .streamlit
COPY --chown=app dashboard.py ./
USER app
CMD [".venv/bin/streamlit", "run", "dashboard.py", "--server.address=0.0.0.0", "--server.headless=true", "--client.toolbarMode=viewer", "--browser.gatherUsageStats=false"]
