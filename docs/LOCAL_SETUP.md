# Windows setup

From the repository directory, create an environment with Python 3.12 and install dependencies.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
ollama pull llama3:latest
ollama pull nomic-embed-text
$env:OLLAMA_BASE_URL = 'http://localhost:11434'
$env:LLM_MODEL = 'llama3:latest'
$env:AGENT_CHECKPOINT_PATH = 'data/agentic_checkpoints.sqlite'
$env:REVIEWER_TOKEN = [guid]::NewGuid().ToString() + [guid]::NewGuid().ToString()
.\.venv\Scripts\python.exe -m uvicorn api:app --host 127.0.0.1 --port 8000
```

Start Streamlit from a second terminal using the same environment values. Reviewer tokens must match in both terminals if both interfaces are used.

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Environment values are read from the process environment. Copying `.env.example` alone does not load its values. Existing local vectors are used when Supabase environment variables are absent. Keep the existing `data/chunks.json`, vector files and re-ranker together.

The environment created in this session uses the app's bundled Python runtime through uv. That runtime path is installation-specific. A standard Python 3.12 installation is recommended for a portable checkout.

# API examples

```powershell
$response = Invoke-RestMethod -Method Post -Uri http://localhost:8000/agentic/query -ContentType 'application/json' -Body '{"query":"Which rule?"}'
$workflowId = $response.workflow_id
Invoke-RestMethod "http://localhost:8000/agentic/workflows/$workflowId"
Invoke-RestMethod -Method Post -Uri "http://localhost:8000/agentic/workflows/$workflowId/review" -Headers @{'X-Reviewer-Token'=$env:REVIEWER_TOKEN} -ContentType 'application/json' -Body '{"decision":"reject","comment":"Insufficient question detail"}'
```

Interactive API documentation is available at `http://localhost:8000/docs`. Review decisions are `approve`, `reject`, or `research_more`. Approval permits further research. It cannot override failed evidence checks. Missing reviewer configuration returns 503, an incorrect reviewer token returns 403, and a workflow that cannot be resumed returns 409.

Workflow status is accessible by workflow ID in this local API. The reviewer token controls review mutations. Multi-user ownership checks and concurrent review across processes remain unverified.

# Verification and deployment

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests
.\.venv\Scripts\python.exe -m src.compare_evaluation
docker compose build
docker compose up
```

Docker build verification requires Docker Desktop. Docker was unavailable during the current local check. Compose mounts the named `agent-checkpoints` volume into both applications and passes the reviewer token from the host environment. Container restart and concurrent-access checks remain unverified.
