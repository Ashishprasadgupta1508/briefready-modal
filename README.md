BriefReady SLM — AI Requirement Extraction
Fine-tuned small language model that extracts requirements from a client
request and separates them into Confirmed / Unclear / Missing, with exact
quotes from the original text. Part of BriefReady (Team AUREN, CodePulse
Hackathon).
Model
Base: Qwen2.5-1.5B-Instruct (1.5B parameters)
Fine-tuning: LoRA (r=32, 36.9M trainable parameters, 2.34% of total)
Dataset: 1,200 labelled client-request examples (English + Hinglish)
Training: Google Colab T4 GPU, 2 epochs, loss 0.205 → 0.016
Deployment
Serving: FastAPI + llama-cpp-python, GGUF Q4_K_M quantization
Platform: AWS EC2 (Mumbai, t3.small), self-hosted
Live API: POST http://13.204.45.92:8000/extract
Health: GET http://13.204.45.92:8000/health
Latency: 9–25s for short requests, up to ~90s for 1000+ character
  requests (processed in chunks)
API
Request:
{
  "rawText": "Build a modern website quickly for my cafe. Need online menu and table booking.",
  "projectType": "website",
  "checklist": ["number_of_pages", "features", "deadline", "budget", "design_style"]
}
Response: items array with category, requirement, status
(CONFIRMED / UNCLEAR / MISSING), quote (verbatim from request, null for
missing) and reason. Descriptive checklist labels are normalized
internally and returned as-is.
Validation & safety nets
Verbatim quote verification — invented quotes are dropped
Vague words (modern, ASAP, jaldi, premium) forced to UNCLEAR
Regex safety net for budget, deadline, pages, content owner, revisions
Long requests processed in chunks so middle features are not missed
Empty request returns all checklist items as MISSING
Files
gguf_api.py — FastAPI serving (llama.cpp GGUF + LoRA adapter)
dataset_v3.jsonl — 1,200 training examples
make_dataset_v3.py — dataset generation
