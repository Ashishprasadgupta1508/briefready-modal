"""BriefReady Step 3 fine-tuned SLM on Modal with llama.cpp GGUF.

Base: Qwen2.5-1.5B-Instruct-Q4_K_M.gguf + LoRA adapter (GGUF).
POST /extract {rawText, projectType, checklist} -> {items: [...]}
GET  /health -> {status, model, model_enabled}
"""
import json

import modal

app = modal.App("briefready-slm")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("build-essential", "cmake")
    .pip_install("llama-cpp-python", "fastapi[standard]", "huggingface_hub")
    .add_local_file("adapter.gguf", "/adapter.gguf")
)

SYSTEM = (
    "You extract requirements from a client request. Reply with JSON only: "
    '{"confirmed":[{"point":str,"quote":str,"checklist_item":str}],'
    '"unclear":[{"point":str,"quote":str,"checklist_item":str}],"missing":[str]}. '
    "Every quote must be copied verbatim from the request. "
    "Vague words like modern, ASAP, jaldi, next month are unclear, not confirmed."
)


@app.cls(image=image, cpu=16, memory=8192, scaledown_window=120, timeout=300)
class Extractor:
    @modal.enter()
    def load(self):
        from huggingface_hub import hf_hub_download
        from llama_cpp import Llama

        model_path = hf_hub_download(
            repo_id="Qwen/Qwen2.5-1.5B-Instruct-GGUF",
            filename="qwen2.5-1.5b-instruct-q4_k_m.gguf",
        )
        self.llm = Llama(
            model_path=model_path,
            lora_path="/adapter.gguf",
            n_ctx=2048,
            n_threads=16,
            verbose=False,
        )

    @modal.method()
    def extract(self, request_text: str, project_type: str, checklist: list) -> dict:
        user = (
            f"Project type: {project_type}\n"
            f"Checklist: {json.dumps(checklist)}\n"
            f"Client request: {request_text}"
        )
        result = self.llm.create_chat_completion(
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

        items = []
        covered = set()
        for status, key in (("CONFIRMED", "confirmed"), ("UNCLEAR", "unclear")):
            for p in parsed.get(key, []):
                quote = p.get("quote", "")
                if quote not in request_text:
                    continue
                item = p.get("checklist_item", "")
                covered.add(item)
                items.append({
                    "category": item,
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


@app.function(image=image)
@modal.asgi_app()
def web():
    from fastapi import FastAPI, Request

    api = FastAPI()
    extractor = Extractor()

    @api.get("/health")
    def health():
        return {"status": "ok", "model": "qwen2.5-1.5b-instruct-q4_k_m+briefready-lora", "model_enabled": True}

    @api.post("/extract")
    async def extract(request: Request):
        body = await request.json()
        request_text = body.get("rawText") or body.get("request_text", "")
        project_type = body.get("projectType") or body.get("project_type", "website")
        checklist = body.get("checklist", [])
        return extractor.extract.remote(request_text, project_type, checklist)

    return api
