"""Manual check of memory against a RUNNING server (run the server with PKA_LLM_BACKEND=mock).

    & $py scripts/try_memory.py          (add --keep to keep the demo data)
"""
import sys
import uuid

import httpx

BASE = "http://localhost:8000/api/v1"


def main(keep: bool) -> int:
    run = uuid.uuid4().hex[:6]
    created_sources: list[str] = []
    with httpx.Client(timeout=60) as client:
        proposal = client.post(
            f"{BASE}/memories/propose",
            json={"text": f"I prefer concise answers for technical topics. Run {run}."},
        ).json()
        print("proposal outcome:", [(p["outcome"], p["memory"]["statement"]) for p in proposal])

        if proposal:
            memory_id = proposal[0]["memory"]["id"]
            print("status before confirm:", proposal[0]["memory"]["status"])
            confirmed = client.post(f"{BASE}/memories/{memory_id}/confirm").json()
            print("status after confirm:", confirmed["status"], "| verification:", confirmed["verification"])

        listing = client.get(f"{BASE}/memories").json()
        print(f"\nmemories total: {listing['total']}")
        for item in listing["items"][:5]:
            print(f"  {item['status']:10} {item['verification']:16} {item['statement']}")

        note = client.post(
            f"{BASE}/sources/notes",
            json={"title": f"RAG {run}", "content": "Retrieval augmented generation lets a model answer from notes."},
        ).json()
        created_sources.append(note["source"]["id"])
        answer = client.post(f"{BASE}/ask", json={"question": "Explain technical RAG concisely"}).json()
        print("\nanswer status:", answer["status"])
        print("memories used:", [m["statement"] for m in answer["memories_used"]])
        print("answer:", answer["answer"][:160])

        if not keep:
            for source_id in created_sources:
                client.delete(f"{BASE}/sources/{source_id}")
            print("\n(demo source removed; use --keep to keep it)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main("--keep" in sys.argv))