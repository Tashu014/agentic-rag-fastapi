# Agentic AI Chatbot with RAG and Tool Integration

General greetings
![General greetings](./1.png)
Document based QA
![Document based QA](./2.png)
Create ticket
![Create ticket](./3.png)
Check status
![Check status](./4.png)

## Overview
This project is an **Agentic AI Chatbot** designed for question answering over internal documents combined with integrated tools for support ticket management. It implements Retrieval-Augmented Generation (RAG) using a vector database (FAISS) and embeddings from Sentence Transformers. The chatbot dynamically decides user intent and either answers from documents or triggers tool actions, showcasing intelligent agentic reasoning.

The application is deployed with environment-variable–based configuration.
Azure OpenAI credentials are intentionally not bundled to avoid leaking paid secrets.
The public endpoint remains accessible, and the system fails gracefully if the LLM is not configured.

## Features
- **Document Ingestion & Chunking:** Supports PDF ingestion with dynamic chunk sizing and overlap for effective retrieval.
- **Vector Database:** FAISS stores document embeddings for fast similarity search.
- **Open-Source Embeddings:** Uses `all-MiniLM-L6-v2` SentenceTransformer model for efficient contextual embeddings.
- **Intent Classification:** Lightweight LLM-powered intent classifier differentiating general greetings, ticket creation, ticket statusfetch, and factual QA.
- **Tool Integration:** 
  - Support Ticketing tool simulating ticket creation and status retrieval.
  - Introduces **randomized ticket status** (`Open`, `InProgress`, `Closed`) for realism.
- **Memory Management:** Per-session conversational memory storing user and assistant messages for context continuity.
- **Azure Mistral LLM API:** Leverages Azure-hosted Mistral model for generating contextual answers.
- **Clean Modular Design:** Uses classes for vector store, memory, ticket tool, intent classifier, LLM client, and main agent.
- **API Design:** Built on FastAPI with `/ask` POST endpoint for Q&A and `/healthz` for health checks.
  
## Smart Implementation Details
- **Dynamic Chunking Strategy:** Chunk size adapts based on document length to balance retrieval granularity and performance.
- **Overlap in Chunks:** 10% overlap to preserve semantic connections across chunks.
- **Robust Index Lookup:** Ignores invalid FAISS search indices to prevent crashes.
- **Random Ticket Status:** Each created ticket randomly assigned a realistic status from a predefined set for testing dynamic workflows.
- **Session-Based Memory:** Conversations are tracked by session id ensuring meaningful conversational context.
- **Error Handling & Timeouts:** External API calls handled safely with informative fallback messages.

### Featuring Dockerfile
1. **First part: Building stuff**
   - Starts with a small Python 3.10 box called `python:3.10-slim`.
   - Goes to the kitchen folder `/app` where all work happens.
   - Sets some rules to keep the Python kitchen clean and fast.
   - Installs important tools (like building blocks and helpers) needed to prepare the app.
   - Copies the recipe list (`requirements.txt`) inside this box.
   - Prepares all the ingredients (Python packages) but doesn’t install them yet—just gets ready by making wheels (like ready-to-use packages).

2. **Second part: Making the final box**
   - Starts again with the small Python 3.10 box (clean starting point).
   - Goes to the same kitchen folder `/app`.
   - Brings the prepared packages (wheels) from the first box and installs them quickly — no mess or leftover files.
   - Copies the whole project code into the box.
   - Creates a new safe user named `appuser` so the app doesn’t run with too much power (better security).
   - Switches to this safe user.
   - Adds a health check to make sure the app inside the box is alive and working.
   - Opens port 8000 so you can talk to the app from outside.
   - Finally, runs the command that starts your app with the server listening on all addresses at port 8000.

### Why it’s cool:

- **Two-step build:** Prepares packages first, then installs cleanly in the final image. This keeps the final box small and neat.
![General greetings](./5.png)
- **Security:** Runs the app as a safe user, not as the "boss", to protect the system.
- **Health check:** Makes sure the app is alive and responsive.
- **Port open:** Listens so you can use the app like calling a friend on phone.
  
## Installation Instructions

Ensure Python 3.9+ is installed. Install all required dependencies with:

```bash
pip3 install fastapi pydantic uvicorn requests sentence-transformers faiss-cpu numpy PyPDF2
```

## How to Run On Local

1. Edit `config.py` to provide your Azure Mistral API endpoint and key.
2. Ingest your documents (PDF) using the `ingest_pdf()` method of the agent.
3. Start the FastAPI app:
```bash
uvicorn main:app --host 0.0.0.0 --port 8000
```

4. Query the chatbot by sending POST requests to `/ask` endpoint with JSON payload:
```bash
{
"query": "who was Marcus Aurelius Antoninus Augustus?"
}
```
```bash
{
"query": "raise a ticket for this"
}
```
```bash
{
"query": "what is the status of ticket TKT-100?"
}
```

## Production-Grade Serving & Scaling

This project incorporates **production-oriented serving mechanisms** inspired by real-world LLM gateways and inference systems. The focus is on predictable latency, controlled concurrency, and system stability under load.

---

### Worker Pool–Based Execution Model

All `/ask` requests are executed through a **bounded worker pool** built using `ThreadPoolExecutor` and `BoundedSemaphore`.

Key characteristics:
- Fixed upper bound on concurrent executions
- Explicit admission control before request execution
- Automatic release of capacity after request completion
- Prevents unbounded thread creation and resource exhaustion

This mirrors **admission control** patterns used in production LLM serving systems.

---

### Token-Aware Request Routing

Requests are dynamically routed based on estimated token cost to balance latency and compute usage.

Routing strategy:
- Light worker pool → short, low-cost queries
- Heavy worker pool → long, high-cost queries

Token estimation uses a fast heuristic (~4 characters ≈ 1 token), avoiding expensive tokenization while remaining effective for routing decisions.

---

### Safe Execution Wrapper

All agent executions are wrapped inside a **SafeExecutor** layer that acts as a protective boundary between the API layer and the agent logic.

The SafeExecutor provides:
- **Execution timing** (`latency_ms`) for every request
- **Hard time limits** to prevent runaway or stuck executions
- **Failure isolation** so one slow or failed request does not impact others

This ensures the system remains responsive even when upstream LLM APIs are slow or unstable.

---

### Thread-Safe Stateful Components

Certain components intentionally maintain in-memory state and are explicitly protected for concurrent access in a multi-threaded environment.

| Component | Thread-Safety Mechanism |
|----------|-------------------------|
| TicketTool | `threading.Lock` to serialize ticket creation and updates |
| Worker admission | `BoundedSemaphore` to enforce backpressure |
| Session memory | Per-session isolation to avoid cross-request interference |

**Operational Note**  
The service is designed to run with **one process and multiple threads**:

```bash
uvicorn main:app --workers 1
```

This guarantees consistent in-memory state while still allowing safe concurrent request handling.

---

## Azure Deployment 

**Deployed on Azure Container Instances (ACI)** - serverless containers with zero quota issues on Free Trial subscriptions.

### Deployment Details

**Why ACI over App Service/Functions:**
Free Trial Limitations:
App Service Plans → Blocked (no paid SKUs allowed)
​Functions Consumption → Dynamic VM quota = 0
​Container Apps → Max 1 global environment quota
​Container Instances → No VM quotas, direct Docker deployment


**Production Deployment Pipeline:**
1. Built multi-stage Dockerfile with explicit Linux platform:
docker build --platform linux/amd64 -t agenticaiacr2026.azurecr.io/agentic-ai-chatbot:v3 .

2. Pushed to private Azure Container Registry (ACR):
agenticaiacr2026.azurecr.io/agentic-ai-chatbot:v3 (Linux/amd64)

3. Deployed via Azure Portal → Container Instances:
- Image: agenticaiacr2026.azurecr.io/agentic-ai-chatbot:v3
- CPU: 1.0 core | Memory: 1.5GiB
- Networking: Public IP + Port 8000 (uvicorn)
- Restart Policy: Always (web server HA)
- DNS Label: east-ai-bot (custom FQDN)

4. Live Endpoint:
http://east-ai-bot.eastus2.azurecontainer.io:8000/healthz 

```json
{
    "apiVersion": "2021-03-01",
    "id": "/subscriptions/c72b3b23-ef90-4fc3-8f11-06a1fb287f5e/resourceGroups/rg-eus2/providers/Microsoft.ContainerInstance/containerGroups/agentic-rag",
    "name": "agentic-rag",
    "type": "microsoft.containerinstance/containergroups",
    "location": "eastus2",
    "tags": {},
    "properties": {
        "sku": "Standard",
        "isCreatedFromStandbyPool": false,
        "provisioningState": "Succeeded",
        "provisioningTimeoutInSeconds": 1800,
        "isCustomProvisioningTimeout": false,
        "containers": [
            {
                "name": "agentic-rag",
                "properties": {
                    "image": "agenticaiacr2026.azurecr.io/agentic-ai-chatbot:v3",
                    "ports": [
                        {
                            "protocol": "TCP",
                            "port": 8000
                        }
                    ],
                    "environmentVariables": [],
                    "configMap": {
                        "keyValuePairs": {}
                    },
                    "instanceView": {
                        "restartCount": 0,
                        "currentState": {
                            "state": "Running",
                            "startTime": "2026-01-12T13:54:47.93Z",
                            "detailStatus": ""
                        },
                        "events": [
                            {
                                "count": 2,
                                "firstTimestamp": "2026-01-12T13:49:07Z",
                                "lastTimestamp": "2026-01-12T13:54:38Z",
                                "name": "Pulling",
                                "message": "pulling image \"agenticaiacr2026.azurecr.io/agentic-ai-chatbot@sha256:06d57e443f6207ab87f76f58181b19bbb9fb4ca2c3acb04d408e11912c82e753\"",
                                "type": "Normal"
                            },
                            {
                                "count": 2,
                                "firstTimestamp": "2026-01-12T13:54:33Z",
                                "lastTimestamp": "2026-01-12T13:54:38Z",
                                "name": "Pulled",
                                "message": "Successfully pulled image \"agenticaiacr2026.azurecr.io/agentic-ai-chatbot@sha256:06d57e443f6207ab87f76f58181b19bbb9fb4ca2c3acb04d408e11912c82e753\"",
                                "type": "Normal"
                            },
                            {
                                "count": 1,
                                "firstTimestamp": "2026-01-12T13:54:47Z",
                                "lastTimestamp": "2026-01-12T13:54:47Z",
                                "name": "Started",
                                "message": "Started container",
                                "type": "Normal"
                            }
                        ]
                    },
                    "resources": {
                        "requests": {
                            "memoryInGB": 1.5,
                            "cpu": 1
                        }
                    }
                }
            }
        ],
        "initContainers": [],
        "imageRegistryCredentials": [
            {
                "server": "agenticaiacr2026.azurecr.io",
                "username": "agenticaiacr2026",
                "isDelegatedIdentity": false
            }
        ],
        "restartPolicy": "Always",
        "ipAddress": {
            "ports": [
                {
                    "protocol": "TCP",
                    "port": 8000
                }
            ],
            "ip": "4.153.76.200",
            "type": "Public",
            "dnsNameLabel": "east-ai-bot",
            "fqdn": "east-ai-bot.eastus2.azurecontainer.io"
        },
        "osType": "Linux",
        "instanceView": {
            "events": [],
            "state": "Running"
        },
        "diagnostics": {
            "logAnalytics": {
                "workspaceId": "76e42314-ec52-4017-a69d-a1228f82fa34",
                "logType": "ContainerInstanceLogs"
            }
        }
    }
}
```
### Live Endpoint Verification

![Public Domain](./6.png)
Health Check
![Health Check](./7.png)
Agent Response
![Agent Response](./8.png)

**Environment Variables (Secrets Management):**
- AZURE_LLM_ENDPOINT → Optional (graceful degradation)
- AZURE_LLM_KEY → Optional (paid credentials excluded)
- PORT → 8000 (uvicorn binds dynamically)


**Cost (Free Tier):**
ACI Billing: $0.000012/second per vCPU + $0.00000144/GB-second memory
1 vCPU + 1.5GB → ~$0.49/hour → $11.76/month (always-on)
Free Trial $200 credit → 17+ months coverage


**Monitoring (Manual):**
- /healthz endpoint → Liveness/readiness probe ready
- ACI Logs: Azure Portal → Container Instances → Logs tab
- Container status: Running/Succeeded/Failed visible instantly

**Scaling Note:** ACI single-container limits horizontal scaling. Multi-container group or AKS required for production traffic.

---

## Limitations & Future Improvements

This project intentionally prioritizes **clarity, control, and production-aligned fundamentals** over full-scale distributed complexity. The following limitations and future improvements are acknowledged explicitly.

---

### Current Limitations

- **In-Memory State Only**  
  Ticket data, session memory, and vector indices are stored in memory and reset on service restart.

- **Single-Process Design**  
  The application is designed to run with one process and multiple threads. Running multiple processes would fragment in-memory state.

- **No External Persistence Layer**  
  Tickets and conversation history are not persisted to a database or cache.

- **Heuristic Token Estimation**  
  Token-aware routing uses a fast character-based heuristic rather than a tokenizer, trading precision for speed.

- **Blocking HTTP Calls**  
  LLM and intent classification calls use synchronous HTTP requests, which rely on thread-based concurrency.

- **No Centralized Observability**  
  Metrics, structured logging, and tracing are not integrated.

---

### Future Improvements

- **External State Storage**  
  Move tickets and session memory to Redis or a database to enable horizontal scaling.

- **Async HTTP Client**  
  Replace blocking HTTP calls with `httpx` or `aiohttp` for more efficient async execution.

- **Accurate Token Accounting**  
  Integrate tokenizer-based token counting for more precise cost-aware routing.

- **Circuit Breakers & Retries**  
  Add per-upstream circuit breakers to protect against repeated LLM API failures.

- **Observability & Metrics**  
  Introduce Prometheus metrics, structured logs, and distributed tracing.

- **Model-Aware Routing**  
  Route requests based on model cost, latency, or capability profiles.
