# 🚀 Startup Advisor AI
### Distilled Silicon Valley Wisdom, Powered by Qwen2.5-7B and Ready for AMD ROCm

[![Hugging Face Model](https://img.shields.io/badge/%F0%9F%A4%97%20Model-Adapter%20%28LoRA%29-ffd21e)](https://huggingface.co/adamabuhamdan/startup-advisor-qwen2.5-7b-lora)
[![Hugging Face Dataset](https://img.shields.io/badge/%F0%9F%93%8A%20Dataset-1.5k%20Examples-blue)](https://huggingface.co/datasets/adamabuhamdan/startup-advisor-dataset)
[![Gradio Space](https://img.shields.io/badge/%F0%9F%92%AC%20Live%20Demo-Gradio%20Space-orange)](https://huggingface.co/spaces/adamabuhamdan/Startup-Advisor-AI)
[![Colab Notebook](https://img.shields.io/badge/%F0%9F%93%93%20Colab%20Notebook-Interactive-green)](https://colab.research.google.com/drive/1xhzuQBf2hOMM8JNSoBXX3CFW0AwUJv8B#scrollTo=xn6PbRWhYZdu)
[![AMD ROCm](https://img.shields.io/badge/AMD-ROCm%20Ready-ED1C24)](https://rocm.docs.amd.com/)

**Startup Advisor AI** is a highly specialized, domain-specific large language model (LLM) developed to act as an expert consultant for startups. Built for the **AMD Developer Hackathon on Lablab.ai**, it transforms generic, academic advice into a highly interactive, prescriptive guidance system that delivers sharp, direct, and actionable insights.

---

## 🔗 Project Links & Resources

| Resource | Link |
|---|---|
| 🤗 HF Model Adapter (LoRA) | [adamabuhamdan/startup-advisor-qwen2.5-7b-lora](https://huggingface.co/adamabuhamdan/startup-advisor-qwen2.5-7b-lora) |
| 📊 HF Training Dataset | [adamabuhamdan/startup-advisor-dataset](https://huggingface.co/datasets/adamabuhamdan/startup-advisor-dataset) |
| 💬 Interactive Live Demo | [Hugging Face Spaces — Gradio](https://huggingface.co/spaces/adamabuhamdan/Startup-Advisor-AI) |
| 📓 Google Colab Notebook | [Fine-tuning & Inference Notebook](https://colab.research.google.com/drive/1xhzuQBf2hOMM8JNSoBXX3CFW0AwUJv8B#scrollTo=xn6PbRWhYZdu) |

---

## 🛑 The Problem vs. ✅ The Solution

### ❌ The Problem

When founders query general-purpose AI models for startup advice, they receive verbose, generic, "wiki-style" essays. These responses typically:

- Lack real-world tactical execution details.
- Fail to map suggestions onto established business frameworks (*The Lean Startup*, *Zero to One*, *Blitzscaling*).
- Offer superficial, outdated, or context-detached examples.

### ✅ The Solution

**Startup Advisor AI** bridges academic business theories with rapid, real-world execution. It delivers immediate, high-impact "bottom-line" advice through a highly structured **4-pillar response format** tailored to the fast-paced realities of modern startup scaling.

---

## ✨ The 4-Pillar Response Architecture

To ensure extreme focus on execution and prevent generic filler, the model was explicitly trained to output advice adhering to a strict, proprietary structural framework:

1. **Direct Actionable Advice** — A powerful, single-sentence opening statement outlining the tactical solution.
2. **Why This Matters** — A deep-dive analytical explanation of the underlying business logic, economic moat, or strategic advantage.
3. **Real-World Example** — A concrete, modern tech case study (with contextual temporal references such as 2025 updates) illustrating the principle in action.
4. **Avoid** — A precise list of critical pitfalls to steer clear of, formatted as clean, program-style variables (e.g., `slow_cycles`, `optimizing_too_early`).

---

## 🔄 Before vs. After Fine-Tuning

> **Prompt:** *I'm at the Scaling stage of building my startup. Give me actionable advice on blitzscaling speed.*

### ❌ Before — Raw Qwen2.5-7B-Instruct

```
Blitzscaling is a strategy for rapid growth and scaling that emphasizes moving quickly
to capture market share before competitors can respond. Here are some actionable steps:

1. Define Your North Star Metrics: Identify key metrics...
2. Build a High-Growth Team: Assemble a team with...
3. Prioritize Customer Feedback: Regularly gather...
4. Optimize Your Business Model: Continuously refine...
```

> *(Verbose, repetitive, generic advice you can find on any basic blog post)*

---

### ✅ After — Startup Advisor AI

```
Prioritize speed over efficiency in blitzscaling—cut cycles, ship faster, and tolerate
short-term waste for long-term dominance.

**Why this matters:** Efficiency can be rebuilt later; speed defines who survives hypergrowth.

**Real-world example (2025):** Vercel shipped AI preview deployments instantly even with
unfinished edge layers.

**Avoid:** `slow_cycles`, `perfecting_features`, `overanalyzing_risks`
```

> *(Sharp, structured, authoritative, and immediately useful)*

---

## 🛠️ Technical Stack & Training Pipeline

| Component | Details |
|---|---|
| **Base Model** | Qwen2.5-7B-Instruct |
| **Dataset** | 1,564 highly curated ChatML instruction-following pairs |
| **Data Sources** | 8 foundational Silicon Valley business books (e.g., *The Lean Startup*, *Zero to One*, *Blitzscaling*) |
| **Fine-Tuning Framework** | Unsloth + TRL (SFTTrainer) with QLoRA (4-bit quantization) |
| **Training Time** | Under 30 minutes on a single free NVIDIA T4 GPU |
| **VRAM Footprint** | Only 5.5 GB |
| **Training Loss** | Converged from **3.65 → 0.55** without overfitting |

---

## 🔴 AMD ROCm Compatibility & Production Deployment

This model was built with high-performance production in mind.

- **100% ROCm Native:** The fine-tuned architecture and LoRA adapters are fully compatible with AMD's ROCm ecosystem.
- **Hardware Deployability:** The model is optimized to run seamlessly on **AMD Instinct™ enterprise GPUs** (such as the MI300) and **AMD Ryzen™ AI-powered PCs** using ROCm's native PyTorch and Hugging Face pipelines.
- **Prototyping Strategy:** While rapid prototyping and initial SFT iteration was accelerated using Unsloth on Colab due to hackathon timeframes, the resulting model adapters are ready to be integrated into any AMD enterprise stack for ultra-low latency inference.

### Quick Start — AMD ROCm Inference

```python
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

base_model_id = "Qwen/Qwen2.5-7B-Instruct"
adapter_id    = "adamabuhamdan/startup-advisor-qwen2.5-7b-lora"

tokenizer = AutoTokenizer.from_pretrained(base_model_id)
model     = AutoModelForCausalLM.from_pretrained(
    base_model_id,
    torch_dtype=torch.float16,
    device_map="auto"   # ROCm picks up AMD GPU automatically
)
model = PeftModel.from_pretrained(model, adapter_id)

messages = [
    {"role": "system",  "content": "You are an expert startup and business advisor."},
    {"role": "user",    "content": "I'm at the Scaling stage. Give me advice on blitzscaling speed."},
]

text   = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(text, return_tensors="pt").to(model.device)

with torch.no_grad():
    output = model.generate(**inputs, max_new_tokens=300, temperature=0.7)

print(tokenizer.decode(output[0], skip_special_tokens=True))
```

---

## 🔮 Future Vision

This model acts as the **foundational cognitive layer** for an upcoming **Agentic Startup Advisor SaaS**.

Future iterations will feature:

- 🔍 **Autonomous RAG Pipelines** — Connecting directly to a company's live metric dashboard (ingesting revenue, churn, customer acquisition cost, and retention).
- 🔄 **Continuous Feedback Loops** — Delivering personalized, context-aware, hyper-tailored advisory sessions synthesized instantly with global business playbooks.
- 🌐 **Multi-Agent Architecture** — Specialized sub-agents for fundraising, product strategy, hiring, and go-to-market execution.

---

## 📄 Citation

```bibtex
@misc{abuhamdan2026startupadvisor,
  author    = {Adam Abu Hamdan},
  title     = {Startup Advisor AI: Distilled Silicon Valley Wisdom via QLoRA Fine-Tuning},
  year      = {2026},
  publisher = {Hugging Face},
  url       = {https://huggingface.co/adamabuhamdan/startup-advisor-qwen2.5-7b-lora}
}
```

---

*Developed by **Adam Abu Hamdan** for the **AMD Developer Hackathon 2026** on [Lablab.ai](https://lablab.ai).*  
*Built with ❤️ to make world-class startup wisdom accessible through AI.*
