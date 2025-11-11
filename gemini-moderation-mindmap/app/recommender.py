from __future__ import annotations
import os, json, math, time
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path
from threading import Lock
from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

try:
    from .schemas import RecommendRecordIn, RecommendQueryOut, ArticleLite
except Exception:
    class RecommendRecordIn(BaseModel):
        user_id: str
        article_id: str
        event: str = Field(..., description="view|like|comment|share|save")
        article_tags: Optional[List[str]] = None

    class ArticleLite(BaseModel):
        id: str
        title: str
        tags: List[str] = []
        created_at: Optional[str] = None
        score: Optional[float] = None

    class RecommendQueryOut(BaseModel):
        user_id: str
        items: List[ArticleLite]

router = APIRouter(prefix="/recommend", tags=["recommend"])

# ========= 資料來源（MongoDB or 檔案） =========
_MONGO_AVAILABLE = False
_mongo_client = None
_mongo_db = None

try:
    from motor.motor_asyncio import AsyncIOMotorClient
    if os.getenv("MONGODB_URI"):
        _MONGO_AVAILABLE = True
except Exception:
    _MONGO_AVAILABLE = False

# ========= 參數（你可以依產品調） =========
EVENT_WEIGHTS = {
    "post": 3.5,      # 發文最高權重
    "view": 0.5,
    "like": 1.0,
    "comment": 2.0,   # 留言加比較多權重
    "share": 2.5,
    "save": 2.0,
}
# 權重衰減：每 7 天衰減到原本的 0.8 倍（指數衰減）
DECAY_HALF_LIFE_DAYS = 14     # 半衰期
DECAY_BASE = 0.5 ** (1.0 / DECAY_HALF_LIFE_DAYS)

# 新鮮度與熱門度加成
FRESHNESS_DAYS = 14           # 新鮮度窗口
POPULARITY_ALPHA = 0.15       # 熱門度係數

# ========= 檔案型儲存 =========
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)
PREFS_PATH = DATA_DIR / "reco_user_prefs.json"
ARTICLES_PATH = DATA_DIR / "articles.json"

_STORE_LOCK = Lock()

# 緩存機制
_article_cache = {}
_cache_timeout = 300  # 5分鐘

def _now_ts() -> float:
    return time.time()

def _load_json(path: Path, default):
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return default
    return default

def _save_json(path: Path, data: Any):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

# ========= MongoDB 連接管理（單例模式） =========
async def _ensure_mongo():
    global _mongo_client, _mongo_db
    
    if _mongo_db:
        return _mongo_db
    
    uri = os.getenv("MONGODB_URI")
    if not uri:
        return None
    
    if not _mongo_client:
        _mongo_client = AsyncIOMotorClient(uri)
        _mongo_db = _mongo_client.get_default_database()
    
    return _mongo_db

async def _get_article(db, article_id: str) -> Optional[Dict[str, Any]]:
    """
    依你實際的 collection 調整：
    - articles: { _id, title, tags:[], created_at, like_count, comment_count, view_count ... }
    """
    if db:
        doc = await db.articles.find_one({"_id": article_id})
        if not doc:
            return None
        return {
            "id": str(doc["_id"]),
            "title": doc.get("title", ""),
            "tags": doc.get("tags", []),
            "created_at": (doc.get("created_at") or datetime.now(timezone.utc)).isoformat(),
            "like_count": doc.get("like_count", 0),
            "comment_count": doc.get("comment_count", 0),
            "view_count": doc.get("view_count", 0),
        }
    # file fallback
    with _STORE_LOCK:
        articles = _load_json(ARTICLES_PATH, [])
        for a in articles:
            if a.get("id") == article_id:
                return a
    return None

async def _get_recent_articles(db, limit: int = 200) -> List[Dict[str, Any]]:
    """獲取最近文章（帶緩存）"""
    now = _now_ts()
    cache_key = f"articles_{limit}"
    
    # 檢查緩存
    if cache_key in _article_cache:
        cached_data, cached_time = _article_cache[cache_key]
        if now - cached_time < _cache_timeout:
            return cached_data
    
    # 查詢數據
    if db:
        cursor = db.articles.find({}).sort([("created_at", -1)]).limit(limit)
        rs = []
        async for doc in cursor:
            rs.append({
                "id": str(doc["_id"]),
                "title": doc.get("title", ""),
                "tags": doc.get("tags", []),
                "created_at": (doc.get("created_at") or datetime.now(timezone.utc)).isoformat(),
                "like_count": doc.get("like_count", 0),
                "comment_count": doc.get("comment_count", 0),
                "view_count": doc.get("view_count", 0),
            })
        _article_cache[cache_key] = (rs, now)
        return rs
    
    with _STORE_LOCK:
        articles = _load_json(ARTICLES_PATH, [])[:limit]
        _article_cache[cache_key] = (articles, now)
        return articles

async def _load_user_prefs(db, user_id: str) -> Dict[str, Any]:
    if db:
        doc = await db.user_tag_prefs.find_one({"user_id": user_id})
        return doc or {"user_id": user_id, "tags": {}, "updated": _now_ts()}
    with _STORE_LOCK:
        data = _load_json(PREFS_PATH, {})
        return data.get(user_id, {"user_id": user_id, "tags": {}, "updated": _now_ts()})

async def _save_user_prefs(db, user_id: str, pref: Dict[str, Any]):
    if db:
        await db.user_tag_prefs.update_one({"user_id": user_id}, {"$set": pref}, upsert=True)
        return
    with _STORE_LOCK:
        data = _load_json(PREFS_PATH, {})
        data[user_id] = pref
        _save_json(PREFS_PATH, data)

def _apply_decay(pref: Dict[str, Any]):
    """應用時間衰減（修復版）"""
    last = pref.get("updated")
    if not last:
        pref["updated"] = _now_ts()
        return
    
    days = max(0.0, (_now_ts() - last) / 86400.0)
    if days <= 0.01:  # 使用小閾值而非 0
        return
    
    factor = DECAY_BASE ** days
    tags = {k: v * factor for k, v in pref.get("tags", {}).items() if v * factor > 1e-6}
    pref["tags"] = tags
    pref["updated"] = _now_ts()

def _popularity_bonus(a: Dict[str, Any]) -> float:
    """計算熱門度加成"""
    likes = a.get("like_count", 0)
    cmts = a.get("comment_count", 0)
    views = a.get("view_count", 0)
    pop = math.log1p(likes * 3 + cmts * 4 + views * 0.2)
    return POPULARITY_ALPHA * pop

def _freshness_boost(a: Dict[str, Any]) -> float:
    """計算新鮮度加成"""
    try:
        dt = datetime.fromisoformat(a.get("created_at", "").replace("Z", "")).replace(tzinfo=None)
    except Exception:
        dt = datetime.utcnow()
    age_days = max(0.0, (datetime.utcnow() - dt).days)
    if age_days > FRESHNESS_DAYS:
        return 0.0
    return (FRESHNESS_DAYS - age_days) / FRESHNESS_DAYS

def _score_article_for_user(pref: Dict[str, Any], a: Dict[str, Any]) -> float:
    """計算文章對用戶的推薦分數"""
    tag_weights = pref.get("tags", {})
    base = sum(tag_weights.get(t, 0.0) for t in a.get("tags", []))
    return base + _freshness_boost(a) + _popularity_bonus(a)

# ========= 對外：你在「發文成功」後呼叫這個 =========
async def on_post_created(user_id: str, article_id: str, article_tags: Optional[List[str]] = None):
    """
    使用者成功「發文」後呼叫：把該文標籤的偏好加上 post 權重。
    """
    db = await _ensure_mongo() if _MONGO_AVAILABLE else None
    a = await _get_article(db, article_id)
    tags = article_tags or (a.get("tags", []) if a else [])
    if not tags:
        return

    pref = await _load_user_prefs(db, user_id)
    _apply_decay(pref)

    w = EVENT_WEIGHTS["post"]
    for t in tags:
        # 發文通常代表長期興趣：給一個「地板值」避免被快速衰減到 0
        new_w = pref["tags"].get(t, 0.0) + w
        pref["tags"][t] = max(new_w, 2.0)   # floor 值
    pref["updated"] = _now_ts()
    await _save_user_prefs(db, user_id, pref)

# ========= 對外：你在「留言建立成功」後呼叫這個 =========
async def on_comment_created(user_id: str, article_id: str, article_tags: Optional[List[str]] = None):
    """留言建立後更新用戶偏好"""
    db = await _ensure_mongo() if _MONGO_AVAILABLE else None
    a = await _get_article(db, article_id)
    tags = article_tags or (a.get("tags", []) if a else [])
    if not tags:
        return

    pref = await _load_user_prefs(db, user_id)
    _apply_decay(pref)
    w = EVENT_WEIGHTS["comment"]
    for t in tags:
        pref["tags"][t] = pref["tags"].get(t, 0.0) + w
    pref["updated"] = _now_ts()
    await _save_user_prefs(db, user_id, pref)

# ========= API：1) 記錄互動（view/like/comment/...） =========
@router.post("/record", response_model=dict)
async def record_interaction(body: RecommendRecordIn):
    db = await _ensure_mongo() if _MONGO_AVAILABLE else None
    w = EVENT_WEIGHTS.get(body.event)
    if w is None:
        raise HTTPException(status_code=422, detail=f"unknown event: {body.event}")

    a = await _get_article(db, body.article_id)
    tags = body.article_tags or (a.get("tags", []) if a else [])
    if not tags:
        return {"ok": True, "updated": False, "reason": "no-tags"}

    pref = await _load_user_prefs(db, body.user_id)
    _apply_decay(pref)
    for t in tags:
        pref["tags"][t] = pref["tags"].get(t, 0.0) + w
    pref["updated"] = _now_ts()
    await _save_user_prefs(db, body.user_id, pref)
    return {"ok": True, "updated": True, "event": body.event, "tags": tags}

# ========= API：2) 取得推薦清單 =========
@router.get("/list", response_model=RecommendQueryOut)
async def get_recommendations(
    user_id: str = Query(...),
    limit: int = Query(20, ge=1, le=100)
):
    db = await _ensure_mongo() if _MONGO_AVAILABLE else None
    pref = await _load_user_prefs(db, user_id)
    _apply_decay(pref)
    arts = await _get_recent_articles(db, limit=400)

    # 冷啟動：沒偏好就用熱門 + 新鮮
    if not pref.get("tags"):
        scored = []
        for a in arts:
            s = _freshness_boost(a) + _popularity_bonus(a)
            scored.append((s, a))
    else:
        scored = [(_score_article_for_user(pref, a), a) for a in arts]

    scored.sort(key=lambda x: x[0], reverse=True)
    items = []
    for s, a in scored[:limit]:
        items.append(ArticleLite(
            id=a["id"], title=a.get("title", ""), tags=a.get("tags", []),
            created_at=a.get("created_at"), score=round(float(s), 4)
        ))
    return RecommendQueryOut(user_id=user_id, items=items)