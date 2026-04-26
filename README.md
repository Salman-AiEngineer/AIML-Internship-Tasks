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
**Status:** Completed ✅

* **Task Objective:** Fine-tune a lightweight LLM to provide empathetic, supportive responses for users experiencing stress and anxiety.
* **Dataset Used:** `empathetic_dialogues` (Facebook AI). *Note: To accommodate local CPU hardware constraints, the model was fine-tuned on a 500-row subset of the data.*
* **Model Applied:** `distilgpt2` (approx. 82M parameters).
* **Technical Implementation & Training:**
  * **Preprocessing:** Engineered a custom formatting pipeline `("User: [prompt] \n Bot: [utterance]")` and tokenized using `AutoTokenizer` with EOS padding.
  * **Fine-Tuning:** Utilized the Hugging Face `Trainer` API. 
  * **Hyperparameters:** `learning_rate=2e-5`, `num_train_epochs=1`, `weight_decay=0.01`, `per_device_train_batch_size=2`.
  * **Hardware:** Executed locally via CPU fallback (`use_cpu=True`).
* **User Interface:** Developed a fully functional, ChatGPT-style web interface using **Streamlit**. 
  * Implemented `@st.cache_resource` for efficient model loading.
  * Utilized `st.session_state` and `st.chat_message` to maintain and render conversation history.
* **Key Results:** The model successfully learned the conversation structure (loss decreased from 1.079 to 1.071). While the constrained training time/data limits the linguistic variety of the bot, it successfully executes the end-to-end Hugging Face fine-tuning and deployment pipeline.
---

## Task 6: House Price Prediction
**Status:** Completed ✅

* **Task Objective:** Predict house prices using property features via Regression models.
* **Dataset Used:** California Housing Dataset (via Scikit-Learn).
* **Model Applied:** Gradient Boosting Regressor.
* **Technical Implementation:**
  * **Preprocessing:** Split data (80/20) and applied `StandardScaler` to normalize feature distributions.
  * **EDA:** Visualized price distributions, feature correlation heatmaps, and geographic price mapping.
  * **Evaluation:** Model achieved an MAE of 0.3717 and RMSE of 0.5422.
* **Key Results & Findings:** The model successfully mapped the non-linear relationships between median income, location, and housing prices. The actual vs. predicted visualization demonstrates a strong predictive fit, with the model accurately capturing underlying price trends despite the artificial price cap in the dataset.