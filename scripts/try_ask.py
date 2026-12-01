"""Manual end-to-end check of /api/v1/ask against a RUNNING server that uses the MOCK model.

Terminal 1:
    $env:PKA_LLM_BACKEND = "mock"
    $env:PKA_EMBEDDING_BACKEND = "test-hashing"
    & $py -m uvicorn --factory app.main:app_factory --port 8000
Terminal 2:
    & $py scripts/try_ask.py        (add --keep to keep the demo notes)
Conversation history rows stay in the database (history deletion arrives in Phase 8).
"""
import sys
import uuid

import httpx

BASE = "http://localhost:8000/api/v1"
NOTES = [
    ("RAG", "Retrieval augmented generation (RAG) lets a model answer from your own notes."),
    ("Agents", "An AI agent plans steps and calls tools until the task is finished."),
    ("Tool calling", "Tool calling lets a model request an action by returning a structured call."),
]
QUESTIONS = [
    "What is retrieval augmented generation?",
    "How could RAG, agents and tool calling work together?",
    "What is the capital of Mongolia?",
]


def show(question: str, body: dict) -> None:
    evidence = body["evidence"]
    print(f"\nQ: {question}")
    print(f"   status: {body['status']} | evidence: {evidence['verdict']} (coverage {evidence['coverage']})")
    print(f"   A: {body['answer']}")
    for citation in body["citations"]:
        print(f"   [{citation['label']}] {citation['source_title']} ({citation['source_type']})")
    if body["warnings"]:
        print("   warnings:", body["warnings"])
    if body["error_code"]:
        print("   error_code:", body["error_code"], "(is the server running with PKA_LLM_BACKEND=mock?)")


def main(keep: bool) -> int:
    run = uuid.uuid4().hex[:6]
    created: list[str] = []
    with httpx.Client(timeout=60) as client:
        for title, text in NOTES:
            response = client.post(
                f"{BASE}/sources/notes",
                json={"title": f"{title} {run}", "content": f"{text} Demo run {run}."},
            )
            response.raise_for_status()
            created.append(response.json()["source"]["id"])
        conversation_id = None
        for question in QUESTIONS:
            payload: dict = {"question": question}
            if conversation_id:
                payload["conversation_id"] = conversation_id
            response = client.post(f"{BASE}/ask", json=payload)
            if response.status_code != 200:
                print(f"\nQ: {question}\n   HTTP {response.status_code}: {response.text}")
                continue
            body = response.json()
            conversation_id = body["conversation_id"]
            show(question, body)
        if not keep:
            for source_id in created:
                client.delete(f"{BASE}/sources/{source_id}")
            print("\n(demo notes removed; use --keep to keep them)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main("--keep" in sys.argv))