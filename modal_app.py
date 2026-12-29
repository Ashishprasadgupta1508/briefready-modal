"""BriefReady Step 3 fine-tuned SLM on Modal.

Serves Qwen2.5-1.5B-Instruct + LoRA adapter with Bappy's contract:
POST /extract {rawText, projectType, checklist} -> {items: [...]}
GET  /health -> {status, model, model_enabled}
"""
import json

import modal

app = modal.App("briefready-slm")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "transformers", "peft", "accelerate", "fastapi[standard]")
    .add_local_dir("briefready-lora", "/adapter")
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
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        base = AutoModelForCausalLM.from_pretrained(
            "Qwen/Qwen2.5-1.5B-Instruct", torch_dtype=torch.float32
        )
        self.model = PeftModel.from_pretrained(base, "/adapter")
        self.model.eval()
        torch.set_num_threads(16)
        self.tokenizer = AutoTokenizer.from_pretrained("/adapter")

    @modal.method()
    def extract(self, request_text: str, project_type: str, checklist: list) -> dict:
        import torch

        user = (
            f"Project type: {project_type}\n"
            f"Checklist: {json.dumps(checklist)}\n"
            f"Client request: {request_text}"
        )
        messages = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": user},
        ]
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(text, return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=256, do_sample=False)
        raw = self.tokenizer.decode(
            out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
        )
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
        return {"status": "ok", "model": "qwen2.5-1.5b-briefready-lora", "model_enabled": True}

    @api.post("/extract")
    async def extract(request: Request):
        body = await request.json()
        request_text = body.get("rawText") or body.get("request_text", "")
        project_type = body.get("projectType") or body.get("project_type", "website")
        checklist = body.get("checklist", [])
        return extractor.extract.remote(request_text, project_type, checklist)

    return api
