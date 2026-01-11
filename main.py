import time
import queue
import threading
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeout
import math
import random
import re
import config
from fastapi import FastAPI
from pydantic import BaseModel
from typing import List, Dict, Optional
import uvicorn
import requests
import json
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import PyPDF2
import uuid
import threading
from collections import defaultdict
import logging
logging.basicConfig(level=logging.INFO)

app = FastAPI()

class VectorStore:
    def __init__(self, embedding_model_name="all-MiniLM-L6-v2", dim=384):
        self.model = SentenceTransformer(embedding_model_name)
        self.dim = dim
        self.index = faiss.IndexFlatL2(self.dim)
        self.texts = []
        self.ids = []
    
    def _embed(self, texts: List[str]) -> np.ndarray:
        embs = self.model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
        return embs

    def add(self, texts: List[str]):
        embs = self._embed(texts)
        self.index.add(embs)
        for t in texts:
            self.texts.append(t)
            self.ids.append(str(uuid.uuid4()))

    def search(self, query: str, k: int = 4):
        q_emb = self._embed([query])
        D, I = self.index.search(q_emb, k)
        result_indices = I[0]
        valid_indices = result_indices[result_indices >= 0]
        hits = []
        for idx in valid_indices:
            if idx < len(self.texts): 
                hits.append(self.texts[idx])
            else:
                pass
        return hits
    
    def clear(self):
        self.index = faiss.IndexFlatL2(self.dim)
        self.texts = []
        self.ids = []

class MemoryStore:
    def __init__(self):
        self.sessions = defaultdict(list)

    def add_message(self, session_id: str, role: str, content: str):
        self.sessions[session_id].append({"role": role, "content": content})

    def get_history(self, session_id: str):
        return self.sessions[session_id]

    def clear(self, session_id: str):
        self.sessions[session_id] = []

class TicketTool:
    def __init__(self):
        self.tickets = {}
        self.lock = threading.Lock()
    
    def create_support_ticket(self, description: str, priority: str = "Medium"):
        with self.lock:
            tid = f"TKT-{str(len(self.tickets) + 100)}"
            status = random.choice(["Open", "InProgress", "Closed"])
            self.tickets[tid] = {"description": description, "priority": priority, "status": status}
            return tid

    def get_ticket_status(self, ticket_id: str):
        return self.tickets.get(ticket_id, {"status": "NotFound"})["status"]

class IntentClassifier:
    def __init__(self, llm_client):
        self.llm = llm_client

    def classify(self, query: str) -> dict:
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a precise intent classifier. "
                    "Classify the user's message into one of the following intents:\n"
                    "1. general_greetings — greetings, small talk, thanks, polite phrases, farewells.\n"
                    "2. create_ticket — user wants to open or raise a new ticket or report an issue.\n"
                    "3. get_ticket_status — user wants to check or know the status of an existing ticket (like TKT-101).\n"
                    "4. doc_qa — user is asking factual, informational, or knowledge-based questions.\n\n"
                    "Respond ONLY with one of these exact labels: general_greetings, create_ticket, get_ticket_status, or doc_qa."
                )
            },
            {"role": "user", "content": query}
        ]

        body = {
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": 5,
            "top_p": 1.0
        }

        try:
            response = requests.post(self.llm.endpoint, headers=self.llm.headers, json=body, timeout=10)
            if response.status_code == 200:
                intent = response.json()["choices"][0]["message"]["content"].strip().lower()
                if intent in ["general_greetings", "create_ticket", "get_ticket_status", "doc_qa"]:
                    return {"intent": intent}
        except Exception as e:
            print("Intent classification failed:", e)

        return {"intent": "doc_qa"}

class AzureLLMClient:
    def __init__(self, endpoint: str, api_key: str, system_prompt: str = "You are an assistant."):
        self.endpoint = endpoint
        self.headers = {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"}
        self.system_prompt = system_prompt
    
    def ask_azure_ai(self, conversation_history: List[Dict], temperature: float = 0.2, max_tokens: int = 512, top_p: float = 1.0, profile_context: str = ""):
        messages = [{"role": "system", "content": f"{self.system_prompt}\n\nUser Profile:\n{profile_context}"}]
        for msg in conversation_history:
            messages.append({"role": msg["role"], "content": msg["content"]})
        body = {"messages": messages, "temperature": temperature, "max_tokens": max_tokens, "top_p": top_p}
        try:
            response = requests.post(self.endpoint, headers=self.headers, json=body, timeout=30)
            if response.status_code == 200:
                return response.json()["choices"][0]["message"]["content"]
            else:
                return f"I'm having trouble connecting right now. Error {response.status_code} {response.text}. Please try again!"
        except Exception as e:
            return f"Sorry, I'm having technical difficulties: {str(e)}"
        
class Agent:
    def __init__(self, vector_store: VectorStore, ticket_tool: TicketTool, intent_classifier: IntentClassifier, llm_client: AzureLLMClient):
        self.vs = vector_store
        self.tickets = ticket_tool
        self.intent = intent_classifier
        self.llm = llm_client
        self.system_prompt = "You are a helpful agent that answers from provided context or uses tools when asked."

    def ingest_pdf(self, path: str, min_chunk_size: int = 400, max_chunk_size: int = 800):
        with open(path, "rb") as f:
            reader = PyPDF2.PdfReader(f)
            text = ""
            for page in reader.pages:
                page_text = page.extract_text() or ""
                page_text = re.sub(r"\s+", " ", page_text.strip())
                text += page_text + "\n"

        words = text.split()
        total_words = len(words)
        num_pages = len(reader.pages)

        if total_words < 2000:
            chunk_size = min_chunk_size
        elif total_words < 10000:
            chunk_size = (min_chunk_size + max_chunk_size) // 2
        else:
            chunk_size = max_chunk_size

        overlap = math.floor(chunk_size * 0.1)
        chunks = []
        start = 0
        while start < total_words:
            end = min(start + chunk_size, total_words)
            chunk = " ".join(words[start:end])
            chunks.append(chunk)
            start += chunk_size - overlap

        self.vs.add(chunks)
        return {
            "path": path,
            "pages": num_pages,
            "total_words": total_words,
            "chunks_created": len(chunks),
            "chunk_size": chunk_size
        }

    def handle(self, query: str, conversation_history: Optional[List[Dict]] = None, profile: str = ""):
        conversation_history = conversation_history or []
        cl = self.intent.classify(query)
        if cl["intent"] == "create_ticket":
            tid = self.tickets.create_support_ticket(description=query, priority="Medium")
            return {"response": f"Created ticket {tid}", "tool": "create_ticket", "ticket_id": tid}
        if cl["intent"] == "get_ticket_status":
            parts = query.split()
            tid = None
            for p in parts:
                if p.upper().startswith("TKT-"):
                    tid = re.sub(r"[^A-Z0-9\-]", "", p.upper())
                    break
            if not tid:
                return {"response": "Please provide a ticket id like TKT-101", "tool": "get_ticket_status"}
            status = self.tickets.get_ticket_status(tid)
            return {"response": f"Ticket {tid} status: {status}", "tool": "get_ticket_status", "status": status}
        context_snippets = self.vs.search(query, k=4)
        conversation_history.append({"role": "user", "content": query})
        system_context = f"Use the following context when answering:\n{json.dumps(context_snippets, indent=2)}"
        conversation_history.insert(0, {"role": "system", "content": system_context})
        answer = self.llm.ask_azure_ai(conversation_history=conversation_history, profile_context=profile)
        return {"response": answer, "tool": "doc_qa", "context": context_snippets}

class AskRequest(BaseModel):
    query: str
    profile: Optional[str] = ""

class WorkerPoolOverloaded(Exception):
    pass


class WorkerPool:
    def __init__(self, max_workers: int, max_queue_size: int):
        self.executor = ThreadPoolExecutor(max_workers=max_workers)
        self.queue = threading.BoundedSemaphore(max_queue_size)

    def submit(self, fn, *args, **kwargs):
        acquired = self.queue.acquire(blocking=False)
        if not acquired:
            raise WorkerPoolOverloaded("System overloaded")

        future = self.executor.submit(fn, *args, **kwargs)

        def _release(_):
            self.queue.release()

        future.add_done_callback(_release)
        return future

class SafeExecutor:
    def __init__(self, agent, timeout_s: int = 25):
        self.agent = agent
        self.timeout_s = timeout_s

    def run(self, *, query, conversation_history, profile):
        start = time.time()
        result = self.agent.handle(
            query,
            conversation_history=conversation_history,
            profile=profile,
        )
        return {
            "data": result,
            "latency_ms": int((time.time() - start) * 1000),
        }

def estimate_tokens(text: str) -> int:
    # crude but fast heuristic: ~4 chars per token
    return max(1, len(text) // 4)

azure_endpoint = config.MISTRAL_MODEL["endpoint"]
azure_api_key = config.MISTRAL_MODEL["api_key"]

light_pool = WorkerPool(max_workers=8, max_queue_size=100)
heavy_pool = WorkerPool(max_workers=3, max_queue_size=30)


TOKEN_THRESHOLD = 1200


vs = VectorStore()
memory = MemoryStore()
ticket_tool = TicketTool()
llm_client = AzureLLMClient(
    endpoint=azure_endpoint,
    api_key=azure_api_key,
    system_prompt="Answer concisely using provided context."
)
intent_classifier = IntentClassifier(llm_client=llm_client)
agent = Agent(
    vector_store=vs,
    ticket_tool=ticket_tool,
    intent_classifier=intent_classifier,
    llm_client=llm_client
)
safe_executor = SafeExecutor(agent, timeout_s=30)

path = "meidtations.pdf"
# if path:
#     agent.ingest_pdf(path)

@app.post("/ask")
def ask(req: AskRequest):
    session_id = req.profile or "Default"
    memory.add_message(session_id, "user", req.query)
    history = memory.get_history(session_id)

    if not azure_endpoint or not azure_api_key:
        return {
            "response": "LLM is not configured.",
            "tool": "configuration_error",
        }

    estimated_tokens = estimate_tokens(req.query)

    pool = light_pool if estimated_tokens < TOKEN_THRESHOLD else heavy_pool

    try:
        future = pool.submit(
            safe_executor.run,
            query=req.query,
            conversation_history=history,
            profile=req.profile or "",
        )

        result = future.result(timeout=35)

    except WorkerPoolOverloaded:
        return {
            "response": "System is busy. Please try again shortly.",
            "tool": "system_overload",
        }

    except FuturesTimeout:
        return {
            "response": "Request timed out. Please retry.",
            "tool": "timeout",
        }

    except Exception as e:
        return {
            "response": f"Internal error: {str(e)}",
            "tool": "error",
        }

    memory.add_message(session_id, "assistant", result["data"]["response"])
    return result["data"]

@app.get("/healthz")
def healthz():
    return {"status": "ok"}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
