
import streamlit as st
import torch
from pypdf import PdfReader
from transformers import AutoTokenizer, AutoModelForCausalLM

# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="PDF Chatbot Using LLM",
    page_icon="📚",
    layout="wide"
)

# ---------------- APPLICATION TITLE ----------------

st.title("📚 PDF Chatbot Using LLM")
st.write("Ask questions from your PDF using Hugging Face Transformers.")

st.info("No API key and no Ollama required.")

# ---------------- MODEL CONFIGURATION ----------------

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

# ---------------- LOAD MODEL ----------------

@st.cache_resource(show_spinner=False)
def load_model():

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True
    )

    model.to("cpu")
    model.eval()

    return tokenizer, model


# ---------------- PDF UPLOAD ----------------

uploaded_file = st.file_uploader(
    "📄 Upload your PDF document",
    type=["pdf"]
)

if uploaded_file is not None:

    try:
        reader = PdfReader(uploaded_file)

        pdf_text = ""

        for page in reader.pages:
            text = page.extract_text()
            if text:
                pdf_text += text + "\n"

        if not pdf_text.strip():
            st.error("No readable text found in this PDF.")
            st.stop()

        st.success("PDF uploaded successfully!")

        st.write("Total Pages:", len(reader.pages))

        # Limit PDF text for lightweight model
        pdf_context = pdf_text[:6000]

        st.subheader("💬 Ask Questions About Your PDF")

        question = st.text_input(
            "Enter your question:"
        )

        if st.button("Generate Answer"):

            if not question.strip():
                st.warning("Please enter a question.")

            else:
                try:
                    with st.spinner(
                        "Loading AI model and generating answer... "
                        "First run may take several minutes."
                    ):

                        tokenizer, model = load_model()

                        messages = [
                            {
                                "role": "system",
                                "content": (
                                    "You are a helpful PDF assistant. "
                                    "Answer only using the provided PDF. "
                                    "If the answer is not in the PDF, "
                                    "say that it is not available in the document."
                                )
                            },
                            {
                                "role": "user",
                                "content": (
                                    f"PDF Content:\n{pdf_context}\n\n"
                                    f"Question: {question}"
                                )
                            }
                        ]

                        prompt = tokenizer.apply_chat_template(
                            messages,
                            tokenize=False,
                            add_generation_prompt=True
                        )

                        inputs = tokenizer(
                            prompt,
                            return_tensors="pt",
                            truncation=True,
                            max_length=2048
                        )

                        with torch.no_grad():
                            outputs = model.generate(
                                **inputs,
                                max_new_tokens=150,
                                do_sample=False,
                                pad_token_id=tokenizer.eos_token_id
                            )

                        input_length = inputs["input_ids"].shape[1]

                        answer_tokens = outputs[0][input_length:]

                        answer = tokenizer.decode(
                            answer_tokens,
                            skip_special_tokens=True
                        )

                    st.subheader("🤖 Chatbot Answer")
                    st.write(answer)

                except Exception as e:
                    st.error("Error while generating answer:")
                    st.exception(e)

    except Exception as e:
        st.error("PDF processing error:")
        st.exception(e)

else:
    st.info("Please upload a PDF document to start chatting.")

# ---------------- FOOTER ----------------

st.divider()
st.caption("PDF-CHATBOT-LLM | Built using Streamlit and Hugging Face Transformers")
