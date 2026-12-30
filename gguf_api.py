"""BriefReady SLM GGUF API — deploy anywhere with Docker."""
import json
import os

from fastapi import FastAPI, Request
from huggingface_hub import hf_hub_download
from llama_cpp import Llama

SYSTEM = (
    "You extract requirements from a client request. Reply with JSON only: "
    '{"confirmed":[{"point":str,"quote":str,"checklist_item":str}],'
    '"unclear":[{"point":str,"quote":str,"checklist_item":str}],"missing":[str]}. '
    "Every quote must be copied verbatim from the request. "
    "Vague words like modern, ASAP, jaldi, next month are unclear, not confirmed."
)

model_path = hf_hub_download(
    repo_id="Qwen/Qwen2.5-1.5B-Instruct-GGUF",
    filename="qwen2.5-1.5b-instruct-q4_k_m.gguf",
)
llm = Llama(
    model_path=model_path,
    lora_path=os.environ.get("ADAPTER_PATH", "adapter.gguf"),
    n_ctx=2048,
    n_threads=int(os.environ.get("THREADS", "4")),
    verbose=False,
)

app = FastAPI()


@app.get("/health")
def health():
    return {"status": "ok", "model": "qwen2.5-1.5b-instruct-q4_k_m+briefready-lora", "model_enabled": True}


@app.post("/extract")
async def extract(request: Request):
    body = await request.json()
    request_text = body.get("rawText") or body.get("request_text", "")
    project_type = body.get("projectType") or body.get("project_type", "website")
    checklist = body.get("checklist", [])
    user = (
        f"Project type: {project_type}\n"
        f"Checklist: {json.dumps(checklist)}\n"
        f"Client request: {request_text}"
    )
    result = llm.create_chat_completion(
        messages=[
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": user},
        ],
        max_tokens=256,
        temperature=0,
    )
    raw = result["choices"][0]["message"]["content"]
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        parsed = {"confirmed": [], "unclear": [], "missing": checklist}
    items, covered = [], set()
    for status, key in (("CONFIRMED", "confirmed"), ("UNCLEAR", "unclear")):
        for p in parsed.get(key, []):
            quote = p.get("quote", "")
            if quote not in request_text:
                continue
            covered.add(p.get("checklist_item", ""))
            items.append({
                "category": p.get("checklist_item", ""),
                "requirement": p.get("point", ""),
                "status": status,
                "quote": quote,
                "reason": "Stated in request" if status == "CONFIRMED" else "Vague, needs clarification",
            })
    for item in checklist:
        if item not in covered:
            items.append({
                "category": item,
                "requirement": item,
                "status": "MISSING",
                "quote": None,
                "reason": "Not mentioned in request",
            })
    return {"items": items}
