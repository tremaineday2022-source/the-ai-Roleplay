# 🧠🎭 the-ai-Roleplay — Deep LLM Persona, Context & Behavioral R&D Lab

Welcome to the lab bench. **the-ai-Roleplay** is an active experimental workspace dedicated to testing how Large Language Models hold persona consistency, long-horizon memory, instruction hierarchy, and multi-character dialogue under real stress.

---

## 🔥 What This Repo Is Built For

- **🎭 Persona Stability Under Pressure:** Testing system-prompt architectures, character cards, and author-note placement so personas don't drift into generic robot talk after 50+ turns.
- **🧠 Long-Horizon Context & Memory Mechanics:** Experimenting with rolling conversation summarization, automatic fact extraction, and keyword-triggered Lorebooks (World Info) to beat context-window amnesia without burning tokens.
- **🔀 Multi-Agent & Group Turn Routing:** Stress-testing single-model multi-character orchestration, variant generation, and timeline branching across OpenAI-compatible endpoints (DeepSeek, Qwen, NEAR AI TEE inference, OpenRouter, and local Ollama).
- **🛡️ Boundary & Prompt-Hierarchy Analysis:** Studying how custom global instructions, character personas, and user turns interact — feeding lessons directly back into our Android client (`Trem-LMM-WEAK`) and defensive LLM firewall (`LMM-ai-engineering-app` / **AegisMind**).

---

## 🔗 Connected Projects in the Ecosystem

| Repo | What It Does |
| :--- | :--- |
| 📱 **`Trem-LMM-WEAK`** | Native Jetpack Compose Android client shipping our Roleplay AI engine (Room v4, Lorebooks, Auto-Memory, Branching, SSE streaming) |
| 🛡️ **`LMM-ai-engineering-app` (AegisMind)** | v8.0.2 OWASP LLM & Agentic SecOps Workbench + 29-flavour Unlimited Red-Team Mutation Engine |

---

> ⚡ **Note:** Build artifacts (`*.apk`) are intentionally git-ignored here to keep the repo lean and source-focused. For research and educational experimentation only.
