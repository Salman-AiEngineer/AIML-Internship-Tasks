READM# DevelopersHub AI/ML Engineering Internship

This repository contains the completed tasks for the AI/ML Engineering Internship at DevelopersHub Corporation (Due: 28 April, 2026). The focus of these tasks is applied machine learning, prompt engineering, and fine-tuning.

---

## Task 4: General Health Query Chatbot (Prompt Engineering)
**Status:** Completed ✅

* **Task Objective:** Create a chatbot capable of answering general health-related queries using a Large Language Model, enforcing strict safety filters to prevent medical diagnoses or prescriptions.
* **Dataset Used:** None (Zero-shot Prompt Engineering).
* **Models Applied:** `Qwen/Qwen2.5-7B-Instruct` (Accessed via Hugging Face Serverless Inference API).
* **Key Results & Findings:** 
  * Successfully designed a system prompt that enforces a "friendly medical assistant" persona.
  * Implemented robust safety guardrails. When tested with standard queries (e.g., "Is paracetamol safe for children?"), the model provided accurate general knowledge while explicitly attaching a disclaimer to "always consult a healthcare provider."
  * Handled API integration using `huggingface_hub` and secured API keys using `.env` and `.gitignore`.

---

## Task 5: Mental Health Support Chatbot (Fine-Tuned)
**Status:** Pending ⏳

* **Task Objective:** Fine-tune a lightweight LLM to provide empathetic responses for stress and anxiety.
* **Dataset Used:** EmpatheticDialogues (Facebook AI).
* **Models Applied:** DistilGPT2 / GPT-Neo (TBD).
* **Key Results & Findings:** *To be updated upon completion.*

---

## Task 6: House Price Prediction
**Status:** Pending ⏳

* **Task Objective:** Predict house prices using property features via Regression models.
* **Dataset Used:** House Price Prediction Dataset (Kaggle).
* **Models Applied:** Linear Regression / Gradient Boosting (TBD).
* **Key Results & Findings:** *To be updated upon completion.*