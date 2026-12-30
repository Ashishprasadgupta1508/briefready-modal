"""BriefReady SLM GGUF API — deploy anywhere with Docker."""
import json
import os
import re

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
    n_ctx=1024,
    n_threads=int(os.environ.get("THREADS", "4")),
    n_batch=1024,
    flash_attn=True,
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
    raw_checklist = body.get("checklist", [])
    # Backend descriptive labels bhejta hai, model short keys par trained hai
    def normalize(item):
        s = item.lower()
        rules = [
            ("platform", "platform"), ("feature", "features"), ("core user", "features"),
            ("budget", "budget"), ("deadline", "deadline"), ("launch", "deadline"),
            ("design", "design_style"), ("page", "number_of_pages"), ("screen", "number_of_pages"),
            ("payment", "payment_gateway"), ("content", "content_owner"),
            ("revision", "revisions"), ("audience", "target_users"), ("target", "target_users"),
            ("catalog", "product_catalog"), ("shipping", "shipping_rules"),
            ("hosting", "hosting"), ("domain", "hosting"), ("maintenance", "hosting"),
        ]
        for kw, key in rules:
            if kw in s:
                return key
        return re.sub(r"[^a-z0-9]+", "_", s).strip("_")[:40]
    checklist = [normalize(i) for i in raw_checklist]
    label_of = dict(zip(checklist, raw_checklist))
    if not request_text.strip():
        return {"items": [{
            "category": item, "requirement": item, "status": "MISSING",
            "quote": None, "reason": "Not mentioned in request",
        } for item in raw_checklist]}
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
    print("RAW:", raw[:500], flush=True)
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        start, end = raw.find("{"), raw.rfind("}")
        try:
            parsed = json.loads(raw[start:end + 1])
        except Exception:
            parsed = {"confirmed": [], "unclear": [], "missing": checklist}
    items, covered = [], set()
    for status, key in (("CONFIRMED", "confirmed"), ("UNCLEAR", "unclear")):
        for p in parsed.get(key, []):
            quote = p.get("quote", "")
            if quote not in request_text:
                continue
            covered.add(p.get("checklist_item", ""))
            vague = ("modern", "premium", "asap", "jaldi", "quickly", "next month",
                     "best quality", "simple", "accha", "jaldi chahiye")
            if status == "CONFIRMED" and any(v in quote.lower() for v in vague):
                status = "UNCLEAR"
            items.append({
                "category": p.get("checklist_item", ""),
                "requirement": p.get("point", ""),
                "status": status,
                "quote": quote,
                "reason": "Stated in request" if status == "CONFIRMED" else "Vague, needs clarification",
            })
    # Safety net: model kabhi budget/pages miss kar deta hai, regex se pakdo
    patterns = {
        "budget": r"(?:₹|Rs\.?|INR)\s?[\d,]+(?:\.\d+)?\s?(?:lakh|lac|k|thousand)?|budget[^\d]{0,20}[\d,]+",
        "number_of_pages": r"\d+\s?(?:pages?|screens?)",
        "deadline": r"\d{1,2}\s?(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*|\d{1,2}/\d{1,2}(?:/\d{2,4})?|(?:in|within|by)\s+\d+\s+(?:days?|weeks?|months?)|\d+\s+(?:days?|weeks?|months?)\s+(?:me|mein|tak|later)",
    }
    for item in checklist:
        key = item.lower()
        if item in covered:
            continue
        for name, pat in patterns.items():
            if name in key or key in name:
                m = re.search(pat, request_text, re.IGNORECASE)
                if m:
                    covered.add(item)
                    items.append({
                        "category": item,
                        "requirement": f"{name.replace('_', ' ').title()}: {m.group(0)}",
                        "status": "CONFIRMED",
                        "quote": m.group(0),
                        "reason": "Stated in request",
                    })
                break
    for item in checklist:
        if item not in covered:
            items.append({
                "category": item,
                "requirement": item,
                "status": "MISSING",
                "quote": None,
                "reason": "Not mentioned in request",
            })
    for it in items:
        it["category"] = label_of.get(it["category"], it["category"])
        if it["status"] == "MISSING":
            it["requirement"] = it["category"]
    return {"items": items}
