# vNexify AI Chatbot — Setup Guide

A RAG-powered chatbot for the vNexify Technologies website using Gemini + ChromaDB.

---

## 📁 Project Structure

```
vNexify-chatbot/
├── app.py              ← Flask backend (RAG + Gemini)
├── requirements.txt    ← Python dependencies
├── static/
│   └── index.html      ← Chat UI (served by Flask)
└── chroma_db/          ← Auto-created vector store
```

---

## 🚀 Setup (3 steps)

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Add your Gemini API Key
Open `app.py` and replace on line ~44:
```python
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "YOUR_GEMINI_API_KEY_HERE")
```
Or set it as an environment variable (recommended):
```bash
export GEMINI_API_KEY="your_key_here"          # Mac/Linux
set GEMINI_API_KEY=your_key_here               # Windows
```
Get a free key at: https://aistudio.google.com/app/apikey

### 3. Run the server
```bash
python app.py
```

Then open **http://localhost:5000** in your browser. 🎉

---

## 💡 How It Works

1. **Load** — Scrapes your website (vnexify-technologies.vercel.app)
2. **Split** — Breaks content into 1000-char chunks with 200-char overlap
3. **Embed** — Converts chunks to vectors using `all-MiniLM-L6-v2`
4. **Store** — Saves vectors in ChromaDB (persisted to `./chroma_db`)
5. **Retrieve** — Finds top-4 relevant chunks for each query
6. **Generate** — Sends chunks + question to Gemini Flash for a response

---

## ⚙️ Customization

| What | Where | How |
|------|-------|-----|
| Website URL | `app.py` line ~18 | Change `web_paths` |
| Chunk size | `app.py` line ~26 | Adjust `chunk_size` / `chunk_overlap` |
| Number of results | `app.py` line ~41 | Change `"k": 4` |
| Gemini model | `app.py` line ~45 | Change model name |
| UI colors/fonts | `static/index.html` | Edit CSS variables in `:root` |

---

## 🖼️ Sample Output

![vNexify AI Assistant Sample Output](assets/sample-output.png)

---

## 🤝 Connect with me

- My website: [https://vnexify-technologies.vercel.app/](https://vnexify-technologies.vercel.app/)
- LinkedIn: [https://www.linkedin.com/in/nikhilkumar-ml-datascientist/](https://www.linkedin.com/in/nikhilkumar-ml-datascientist/)
