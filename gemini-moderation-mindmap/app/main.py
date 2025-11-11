import os
from typing import List, Optional
from fastapi import FastAPI, HTTPException, Depends
from fastapi.concurrency import run_in_threadpool
from google import genai
from pydantic import ValidationError, BaseModel

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

from .schemas import (
    ModerateIn, ModerateOut, 
    SummarizeIn, SummarizeOut, 
    SummarizeThreadIn, SummarizeThreadOut,
    TagIn, TagOut, LabelOption
)
from .moderation import run_moderation
from .summarizer import run_summarize, run_summarize_thread
from . import analysis
from .tagger import (
    run_tagging, 
    get_label_bank, 
    add_label, 
    add_labels_batch, 
    remove_label, 
    update_label
)
from .recommender import router as recommend_router

app = FastAPI(title="Gemini 2.5 - Moderation & Mindmap Summarizer", version="1.0.0")

# 註冊路由
app.include_router(analysis.router, prefix="/api/v1", tags=["Analysis"])
app.include_router(recommend_router, prefix="/api/v1")

# 初始化 Gemini Client (單例模式)
_gemini_client = None

def get_gemini_client():
    global _gemini_client
    if _gemini_client is None:
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise HTTPException(500, "GEMINI_API_KEY not configured")
        _gemini_client = genai.Client(api_key=api_key)
    return _gemini_client

# 模型配置
MODEL_PRO = os.getenv("MODEL_MODERATE", "gemini-2.0-flash-exp")
MODEL_SUM = os.getenv("MODEL_SUMMARIZE", "gemini-2.0-flash-exp")
MODEL_TAG = os.getenv("MODEL_TAG", "gemini-2.0-flash-exp")

@app.get("/health")
def health():
    return {"ok": True, "version": "1.0.0"}

@app.post("/moderate/text", response_model=ModerateOut)
async def moderate_text(body: ModerateIn):
    try:
        client = get_gemini_client()
        return await run_in_threadpool(run_moderation, client, MODEL_PRO, body)
    except Exception as e:
        raise HTTPException(500, f"moderation error: {e}")

@app.post("/summarize/comments", response_model=SummarizeOut)
async def summarize_comments(body: SummarizeIn):
    try:
        if not body.comments:
            raise HTTPException(status_code=422, detail="comments is required")

        client = get_gemini_client()
        data = await run_in_threadpool(
            run_summarize,
            client=client,
            comments=body.comments,
            topic=body.topic,
            model=MODEL_SUM,
            temperature=0.2
        )
        
        if "error" in data:
            raise HTTPException(status_code=422, detail=data["error"])
        
        return SummarizeOut(**data)
    
    except ValidationError as ve:
        raise HTTPException(status_code=422, detail=str(ve))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"summarize error: {e}")
    
@app.post("/summarize/thread", response_model=SummarizeThreadOut)
async def summarize_thread(body: SummarizeThreadIn):
    try:
        if not body.article_text or not body.comments:
            raise HTTPException(status_code=422, detail="article_text and comments are required")
        
        client = get_gemini_client()
        result = await run_in_threadpool(
            run_summarize_thread,
            client=client,
            model=MODEL_SUM,
            payload=body,
            temperature=0.2
        )

        return result
    except ValidationError as ve:
        raise HTTPException(status_code=422, detail=str(ve))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"summarize_thread error: {e}")
    
# ======== Label Bank 管理 API ========

@app.get("/labels/bank", response_model=List[LabelOption])
def get_labels():
    """取得所有標籤"""
    return get_label_bank()

@app.post("/labels/bank", response_model=dict)
def create_label(label: LabelOption):
    """新增單個標籤"""
    success = add_label(label)
    if not success:
        raise HTTPException(
            status_code=400, 
            detail=f"Label with key '{label.key}' already exists"
        )
    return {
        "status": "ok", 
        "message": f"Label '{label.label}' added successfully",
        "label": label.dict()
    }

class BatchAddLabelsRequest(BaseModel):
    labels: List[LabelOption]

@app.post("/labels/bank/batch", response_model=dict)
def create_labels_batch(request: BatchAddLabelsRequest):
    """批次新增標籤（用於審核後加入新標籤）"""
    result = add_labels_batch(request.labels)
    return {
        "status": "ok",
        "message": f"Added {result['total_added']} labels, skipped {result['total_skipped']} duplicates",
        **result
    }

@app.delete("/labels/bank/{key:path}", response_model=dict)
def delete_label_endpoint(key: str):
    """刪除標籤 (key 格式: topics/親子關係)"""
    success = remove_label(key)
    if not success:
        raise HTTPException(
            status_code=404, 
            detail=f"Label with key '{key}' not found"
        )
    return {
        "status": "ok", 
        "message": f"Label '{key}' deleted successfully"
    }

@app.put("/labels/bank/{key:path}", response_model=dict)
def update_label_endpoint(key: str, label: LabelOption):
    """更新標籤"""
    if key != label.key:
        raise HTTPException(
            status_code=400, 
            detail="Key in path must match key in body"
        )
    success = update_label(key, label)
    if not success:
        raise HTTPException(
            status_code=404, 
            detail=f"Label with key '{key}' not found"
        )
    return {
        "status": "ok", 
        "message": f"Label '{key}' updated successfully",
        "label": label.dict()
    }

# ======== Tagging API ========

@app.post("/tag/text", response_model=TagOut)
def tag_text(body: TagIn):
    try:
        client = get_gemini_client()
        return run_tagging(client, body, model_name=MODEL_TAG)
    except ValidationError as ve:
        raise HTTPException(status_code=422, detail=str(ve))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"tagging error: {e}")