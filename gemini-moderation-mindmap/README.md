# Gemini Moderation & Mindmap Summarizer (FastAPI)

A minimal FastAPI backend using **Google Gemini 2.5** for:

1. **Text moderation** (`/moderate/text`) – returns action (allow/warn/block), overall_risk, per-category harms, and suggested rewrite.
2. **Comment summarization to mind map** (`/summarize/comments`) – returns a tree JSON plus **Mermaid** and **Markmap** strings for visualization.

## 1) Setup

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Environment variables (Developer API)

```bash
export GEMINI_API_KEY="YOUR_API_KEY"
```

### (Optional) Vertex AI route

```bash
export GOOGLE_GENAI_USE_VERTEXAI=True
export GOOGLE_CLOUD_PROJECT="your-gcp-project-id"
export GOOGLE_CLOUD_LOCATION="global"
# No need for GEMINI_API_KEY if using Vertex AI service auth.
```

## 2) Run

```bash
uvicorn app.main:app --reload --port 9000
```

API docs at: `http://localhost:9000/docs`

## 3) Test

**Moderation**
```bash
curl -X POST http://localhost:9000/moderate/text   -H "Content-Type: application/json"   -d '{"text":"我要去揍版主，你們這群XX。", "context":"親子溝通版"}'
```

**Summarization / Mindmap**
```bash
curl -X POST http://localhost:9000/summarize/comments   -H "Content-Type: application/json"   -d '{"topic":"學校午餐討論","comments":["今天的便當太油","可以多一點蔬菜嗎","價格偏貴","我覺得口味不錯","份量不太夠"]}'
```

## 4) Simple Front-end Demo

Open `static/index.html` in your browser. It calls the API, then renders **Mermaid** and **Markmap** mind maps.
