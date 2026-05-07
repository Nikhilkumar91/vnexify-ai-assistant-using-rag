"""
vNexify Technologies - RAG Chatbot Backend
Run: python app.py
Then open: http://localhost:5000
"""

from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
import os
import time

app = Flask(__name__, static_folder="static")
CORS(app)

# Cost-control and abuse-protection defaults (override with env vars).
MAX_INPUT_CHARS = int(os.environ.get("MAX_INPUT_CHARS", "500"))
MAX_OUTPUT_TOKENS = int(os.environ.get("MAX_OUTPUT_TOKENS", "220"))
RATE_LIMIT_REQUESTS = int(os.environ.get("RATE_LIMIT_REQUESTS", "20"))
RATE_LIMIT_WINDOW_SECONDS = int(os.environ.get("RATE_LIMIT_WINDOW_SECONDS", "60"))
REQUEST_LOG = {}

# ============================================
# STEP 1: Load & Setup RAG (runs once on start)
# ============================================

print("[INFO] Loading website data and setting up RAG pipeline...")

from langchain_community.document_loaders import WebBaseLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_chroma import Chroma
import google.generativeai as genai

# Load website
loader = WebBaseLoader(web_paths=("https://vnexify-technologies.vercel.app/",))
docs = loader.load()
print(f"[OK] Documents Loaded: {len(docs)}")

# Split into chunks
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
splits = text_splitter.split_documents(docs)
print(f"[OK] Total Chunks: {len(splits)}")

# Embeddings
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
print("[OK] Embeddings Loaded")

# Vector store
vectorstore = Chroma.from_documents(
    documents=splits,
    embedding=embeddings,
    persist_directory="./chroma_db"
)
retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
print("[OK] Vector Store Ready")

# Gemini setup (set GEMINI_API_KEY in your environment)
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise RuntimeError("GEMINI_API_KEY is not set. Please configure it in environment variables.")
genai.configure(api_key=GEMINI_API_KEY)


def get_gemini_model():
    preferred_models = [
        "models/gemini-1.5-flash-latest",
        "models/gemini-1.5-flash",
        "models/gemini-1.5-pro-latest",
        "models/gemini-1.5-pro",
        "models/gemini-pro",
    ]

    try:
        available = list(genai.list_models())
        generate_models = [
            m.name for m in available if "generateContent" in getattr(m, "supported_generation_methods", [])
        ]

        for name in preferred_models:
            if name in generate_models:
                print(f"[OK] Using Gemini model: {name}")
                return genai.GenerativeModel(name)

        if generate_models:
            fallback_name = generate_models[0]
            print(f"[WARN] Preferred model not found. Using: {fallback_name}")
            return genai.GenerativeModel(fallback_name)
    except Exception as e:
        print(f"[WARN] Could not list Gemini models: {e}")

    # Final fallback: common model id format accepted by newer releases.
    fallback_name = "gemini-1.5-flash"
    print(f"[WARN] Falling back to: {fallback_name}")
    return genai.GenerativeModel(fallback_name)


model = get_gemini_model()
print("[OK] Gemini Model Ready")
print("[INFO] Server starting at http://localhost:5000\n")


# ============================================
# STEP 2: API Routes
# ============================================

@app.route("/")
def index():
    index_path = os.path.join(app.root_path, "index.html")
    if os.path.exists(index_path):
        return send_file(index_path)
    return jsonify({"error": "index.html not found"}), 404


@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json(silent=True) or {}
    query = data.get("message", "").strip()
    client_ip = request.headers.get("X-Forwarded-For", request.remote_addr or "unknown").split(",")[0].strip()

    if not query:
        return jsonify({"error": "Empty message"}), 400
    if len(query) > MAX_INPUT_CHARS:
        return jsonify(
            {
                "error": f"Message too long. Max {MAX_INPUT_CHARS} characters allowed.",
            }
        ), 413

    now = time.time()
    recent_requests = REQUEST_LOG.get(client_ip, [])
    recent_requests = [ts for ts in recent_requests if now - ts < RATE_LIMIT_WINDOW_SECONDS]
    if len(recent_requests) >= RATE_LIMIT_REQUESTS:
        return jsonify(
            {
                "error": "Too many requests. Please wait a minute and try again.",
            }
        ), 429
    recent_requests.append(now)
    REQUEST_LOG[client_ip] = recent_requests

    try:
        # Retrieve relevant docs
        results = retriever.get_relevant_documents(query)
        context = "\n\n".join([doc.page_content for doc in results])

        prompt = f"""You are a helpful assistant for vNexify Technologies.
Answer the user's question based on the context provided below.
Be concise, friendly, and professional. If the context doesn't contain enough info, say so politely.

Context:
{context}

User Question: {query}

Answer:"""

        response = model.generate_content(
            prompt,
            generation_config={
                "max_output_tokens": MAX_OUTPUT_TOKENS,
                "temperature": 0.3,
            },
        )
        return jsonify({"reply": response.text})

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(debug=False, port=5000)
