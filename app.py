import streamlit as st
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

# UI Configuration
st.set_page_config(page_title="Mental Health Bot", page_icon="🫂")
st.title("Mental Health Support Chatbot")
st.caption("A fine-tuned DistilGPT2 AI (Trained on EmpatheticDialogues)")

@st.cache_resource
def load_model():
    model_path = "./mental_health_bot_final"
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    return tokenizer, model, device

try:
    tokenizer, model, device = load_model()
except Exception as e:
    st.error("Model not found! Did you run the training notebook and save it to ./mental_health_bot_final ?")
    st.stop()

# Initialize session state to remember chat history
if "messages" not in st.session_state:
    st.session_state.messages =[{"role": "assistant", "content": "Hi there. I'm here to listen. How are you feeling today?"}]
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


if prompt := st.chat_input("Type your message here..."):
    st.chat_message("user").markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})
    formatted_prompt = f"User: {prompt}\nBot:"
    inputs = tokenizer(formatted_prompt, return_tensors="pt").to(device)
    
    with st.spinner("Thinking..."):
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=40,       # Keep it short so it doesn't hallucinate
                temperature=0.7,
                pad_token_id=tokenizer.eos_token_id,
                do_sample=True,
                top_k=50,
                top_p=0.9
            )
        
        full_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        bot_reply = full_text.split("Bot:")[-1].strip()

        if not bot_reply:
            bot_reply = "I understand. Please tell me more."

    with st.chat_message("assistant"):
        st.markdown(bot_reply)
    st.session_state.messages.append({"role": "assistant", "content": bot_reply})