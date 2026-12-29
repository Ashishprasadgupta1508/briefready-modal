# BriefReady SLM — Step 3 Extraction

Fine-tuned small language model that extracts requirements from a client
request and separates them into Confirmed / Unclear / Missing, with exact
quotes from the original text.

## Model
- Base: Qwen2.5-1.5B-Instruct (1.5B parameters)
- Fine-tuning: LoRA (r=32, 36.9M trainable parameters, 2.34% of total)
- Dataset: 1,200 synthetic client-request examples (English + Hinglish)
- Training: Google Colab T4 GPU, 2 epochs, loss 0.205 → 0.016

## Deployment
- Serving: llama-cpp-python + Qwen2.5-1.5B-Instruct-Q4_K_M.gguf
- Platform: Modal (CPU, 16 cores), ~14 seconds per request
- Live API: POST https://ashishprasadgupta1508--briefready-slm-web.us-east.modal.run/extract
- Health: GET https://ashishprasadgupta1508--briefready-slm-web.us-east.modal.run/health

## API
Request:
```json
{
  "rawText": "Build a modern website quickly for my cafe. Need online menu and table booking.",
  "projectType": "website",
  "checklist": ["number_of_pages", "features", "deadline", "budget", "design_style"]
}
```

Response: `items` array with `category`, `requirement`, `status`
(CONFIRMED / UNCLEAR / MISSING), `quote` (verbatim from request, null for
missing) and `reason`.

## Files
- `modal_gguf_app.py` — Modal deployment (llama.cpp GGUF serving)
- `make_dataset_v3.py` — synthetic dataset generation
- `dataset_v3.jsonl` — 1,200 training examples
