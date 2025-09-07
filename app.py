import streamlit as st
import whisper
from transformers import pipeline
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import tempfile


st.set_page_config(page_title="Lecture Summarizer with Q&A", layout="wide")
# ------------------------------
# 1. Load Models
# ------------------------------
@st.cache_resource
def load_models():
    asr_model = whisper.load_model("base")  # can change to "small" or "medium"
    summarizer = pipeline("summarization", model="facebook/bart-large-cnn")
    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    return asr_model, summarizer, embedder

asr_model, summarizer, embedder = load_models()

# ------------------------------
# 2. Extract transcript from audio/video
# ------------------------------
def transcribe_media(file):
    result = asr_model.transcribe(file)
    return result["text"]

# ------------------------------
# 3. Summarization
# ------------------------------
# ------------------------------
# Summarization Helper
# ------------------------------
def chunk_text(text, chunk_size=900):
    """
    Split text into chunks of roughly `chunk_size` words
    so they fit within the 1024-token limit of BART.
    """
    words = text.split()
    for i in range(0, len(words), chunk_size):
        yield " ".join(words[i:i+chunk_size])


def summarize_text(text, summarizer, max_len=130, min_len=50):
    """
    Summarize long transcripts safely by chunking first,
    summarizing each chunk, and then summarizing the summaries.
    """
    chunks = list(chunk_text(text))
    summaries = []

    for chunk in chunks:
        try:
            summary = summarizer(
                chunk,
                max_length=max_len,
                min_length=min_len,
                do_sample=False
            )[0]['summary_text']
            summaries.append(summary)
        except Exception as e:
            print(f"⚠️ Summarizer failed on chunk: {e}")
            continue

    # If multiple summaries → combine & summarize again
    if len(summaries) > 1:
        combined = " ".join(summaries)
        final_summary = summarizer(
            combined,
            max_length=max_len,
            min_length=min_len,
            do_sample=False
        )[0]['summary_text']
        return final_summary
    elif summaries:
        return summaries[0]
    else:
        return "⚠️ No summary could be generated."


# ------------------------------
# 4. Build FAISS index
# ------------------------------
def build_index(transcript, embedder):
    sentences = transcript.split(". ")
    embeddings = embedder.encode(sentences)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(np.array(embeddings))
    return sentences, index

def answer_query(query, sentences, index, embedder, summarizer):
    q_embed = embedder.encode([query])
    D, I = index.search(np.array(q_embed), k=3)
    context = " ".join([sentences[i] for i in I[0]])
    answer = summarizer(context, max_length=100, min_length=30, do_sample=False)[0]['summary_text']
    return context, answer

# ------------------------------
# 5. Streamlit App UI
# ------------------------------

st.title("🎓 Automatic Lecture Summarizer with Q&A")
st.markdown("Upload a lecture **audio or video file** to generate summaries, notes, and ask questions.")

uploaded_file = st.file_uploader("Upload Lecture (mp3, wav, mp4, mkv)", type=["mp3", "wav", "mp4", "mkv"])

if uploaded_file is not None:
    # Save to temp file for Whisper
    with tempfile.NamedTemporaryFile(delete=False, suffix=uploaded_file.name.split(".")[-1]) as tmp:
        tmp.write(uploaded_file.read())
        tmp_path = tmp.name

    # Show video preview if it's a video
    if uploaded_file.type.startswith("video"):
        st.video(uploaded_file)

    with st.spinner("Transcribing lecture..."):
        transcript = transcribe_media(tmp_path)

    st.subheader("📜 Transcript")
    st.write(transcript[:1000] + "..." if len(transcript) > 1000 else transcript)

    with st.spinner("Summarizing lecture..."):
        summary = summarize_text(transcript, summarizer)

    st.subheader("📝 Summary")
    st.success(summary)

    # Build index for Q&A
    sentences, index = build_index(transcript, embedder)

    st.subheader("💬 Ask Questions")
    user_q = st.text_input("Type your question about the lecture:")
    if st.button("Get Answer") and user_q:
        with st.spinner("Finding answer..."):
            context, answer = answer_query(user_q, sentences, index, embedder, summarizer)
        st.markdown("**Answer:** " + answer)
        with st.expander("See supporting context"):
            st.write(context)
