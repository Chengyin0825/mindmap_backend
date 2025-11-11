from fastapi import APIRouter, HTTPException
from typing import List, Dict, Any, Optional
from pydantic import BaseModel
from enum import Enum
import itertools
import json
from pathlib import Path
from threading import Lock

router = APIRouter(tags=["analysis"])

# ========= In-memory store (with simple file persistence) =========
_STORE_LOCK = Lock()
_STORE: Dict[str, Any] = {}
BASE_DIR = Path(__file__).parent.parent
PERSIST_PATH = BASE_DIR / "data" / "analysis_latest.json"

def _load_persisted():
    if PERSIST_PATH.exists():
        try:
            with PERSIST_PATH.open("r", encoding="utf-8") as f:
                data = json.load(f)
            with _STORE_LOCK:
                _STORE.clear()
                _STORE.update(data)
        except Exception:
            pass

def _save_persisted(data: Dict[str, Any]):
    PERSIST_PATH.parent.mkdir(parents=True, exist_ok=True)
    with PERSIST_PATH.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

_load_persisted()

# ========= Enums / Models used by our API responses =========
class VisualizationType(str, Enum):
    MINDMAP = "mindmap"
    BAR_CHART = "bar_chart"
    PIE_CHART = "pie_chart"
    TABLE = "table"

class Priority(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"

class Representative(BaseModel):
    id: str
    text: str
    relevance_score: float = 1.0

class Action(BaseModel):
    id: str
    text: str
    priority: Priority = Priority.MEDIUM
    difficulty: str = "medium"

class Cluster(BaseModel):
    id: str
    label: str
    size: int
    count: int
    keywords: List[str]
    color: str
    sentiment: Dict[str, int]
    representatives: List[Representative]
    summary: str
    actions: List[Action]

# ========= Input schema (接收 Postman 的 summarize 結果) =========
class SummarizeClusterIn(BaseModel):
    label: str
    size: int
    keywords: List[str]
    representatives: List[str]
    sentiment: Optional[str] = None
    perspective: Optional[Any] = None
    actions: Optional[Any] = None

class SummarizeIn(BaseModel):
    mindmap: Dict[str, Any]
    mermaid: Optional[str] = None
    markmap_md: Optional[str] = None
    clusters: List[SummarizeClusterIn]
    overall_summary: Optional[str] = None
    top_insights: Optional[List[str]] = None
    cluster_summaries: Optional[List[Dict[str, Any]]] = None
    coverage: Optional[float] = None
    unclustered: Optional[List[str]] = None

# ========= helpers to transform input -> output =========
_COLOR_PALETTE = ["#667eea", "#a78bfa", "#34d399", "#fbbf24", "#60a5fa", "#f472b6", "#fb7185", "#22d3ee"]

def _ensure_data_loaded() -> Dict[str, Any]:
    with _STORE_LOCK:
        if not _STORE:
            raise HTTPException(status_code=404, detail="No analysis data found. POST /api/v1/analysis/ingest first.")
        return _STORE.copy()  # 返回副本避免外部修改

def _build_tree_from_mindmap(mindmap: Dict[str, Any]) -> Dict[str, Any]:
    """直接回傳 mindmap 結構；若你前端需要更特定格式可在此轉換"""
    return {"type": "tree", "root": mindmap}

def _build_clusters_from_input(clusters_in: List[SummarizeClusterIn]) -> List[Cluster]:
    palette = itertools.cycle(_COLOR_PALETTE)
    out: List[Cluster] = []
    for idx, c in enumerate(clusters_in, start=1):
        reps = [Representative(id=f"r{idx}-{i+1}", text=t) for i, t in enumerate(c.representatives)]
        # 預設中性情緒（如果你之後有情緒分析就改這裡）
        sent = {"pos": 0, "neu": c.size, "neg": 0}
        out.append(Cluster(
            id=f"c{idx}",
            label=c.label,
            size=c.size,
            count=c.size,
            keywords=c.keywords,
            color=next(palette),
            sentiment=sent,
            representatives=reps,
            summary="",
            actions=[]
        ))
    return out

def _fill_cluster_summaries_actions(clusters: List[Cluster], cluster_summaries: Optional[List[Dict[str, Any]]]):
    if not cluster_summaries:
        return
    # 依 label 對應 summary/actions
    by_label = {c["label"]: c for c in cluster_summaries if "label" in c}
    for cl in clusters:
        if cl.label in by_label:
            item = by_label[cl.label]
            if "summary" in item and isinstance(item["summary"], str):
                cl.summary = item["summary"]
            if "actions" in item and isinstance(item["actions"], list):
                cl.actions = [Action(id=f"a-{cl.id}-{i+1}", text=text) for i, text in enumerate(item["actions"])]

def _generate_pie_syntax(clusters: List[Cluster]) -> str:
    lines = ['pie title 需求分布']
    for c in clusters:
        lines.append(f'  "{c.label}" : {c.size}')
    return "\n".join(lines)

# ========= ingest endpoint =========
@router.post("/analysis/ingest")
async def ingest_analysis(payload: SummarizeIn):
    """接收並儲存分析數據"""
    data = payload.dict()
    with _STORE_LOCK:
        _STORE.clear()
        _STORE.update(data)
    _save_persisted(data)
    return {"status": "ok", "message": "analysis data ingested"}

# ========= read endpoints =========
@router.get("/analysis/complete")
async def get_complete_analysis():
    """取得完整分析結果"""
    data = _ensure_data_loaded()

    mindmap = data.get("mindmap", {})
    mermaid = data.get("mermaid", "")
    clusters_in = [
        SummarizeClusterIn(**c) if not isinstance(c, SummarizeClusterIn) else c 
        for c in data.get("clusters", [])
    ]
    overall_summary = data.get("overall_summary", "")
    top_insights = data.get("top_insights") or []

    clusters = _build_clusters_from_input(clusters_in)
    _fill_cluster_summaries_actions(clusters, data.get("cluster_summaries"))

    stats = {
        "cluster_distribution": [
            {"label": c.label, "value": c.size, "color": c.color} 
            for c in clusters
        ],
        "sentiment_distribution": {
            "pos": sum(c.sentiment["pos"] for c in clusters),
            "neu": sum(c.sentiment["neu"] for c in clusters),
            "neg": sum(c.sentiment["neg"] for c in clusters)
        },
        "keyword_frequency": [
            {"keyword": kw, "count": 1} 
            for c in clusters for kw in c.keywords
        ]
    }

    mermaid_map = {
        "mindmap": mermaid if isinstance(mermaid, str) and mermaid.strip() else "mindmap\n  root((心智圖))",
        "pie": _generate_pie_syntax(clusters),
        "flowchart": "graph TD\n  A[根節點]-->B[群集視圖]"
    }

    return {
        "meta": {
            "source": "ingested", 
            "coverage": data.get("coverage")
        },
        "visualizations": {
            "recommended": [
                {"type": VisualizationType.MINDMAP, "use_for": ["階層概念圖"], "data_key": "mermaid.mindmap"},
                {"type": VisualizationType.BAR_CHART, "use_for": ["群集大小比較"], "data_key": "chart.cluster_bars"},
                {"type": VisualizationType.TABLE, "use_for": ["管理報表/檢視"], "data_key": "table.clusters"},
                {"type": VisualizationType.PIE_CHART, "use_for": ["占比概覽"], "data_key": "mermaid.pie"},
            ]
        },
        "hierarchy": _build_tree_from_mindmap(mindmap),
        "clusters": [c.dict() for c in clusters],
        "statistics": stats,
        "insights": {
            "top_insights": top_insights,
            "overall_summary": overall_summary,
        },
        "mermaid_syntax": mermaid_map,
        "export_formats": {
            "csv": "/downloads/analysis.csv", 
            "excel": "/downloads/analysis.xlsx"
        }
    }

@router.get("/analysis/hierarchy")
async def get_hierarchy_only():
    """僅取得階層結構"""
    data = _ensure_data_loaded()
    return _build_tree_from_mindmap(data.get("mindmap", {}))

@router.get("/analysis/clusters")
async def get_clusters_only():
    """僅取得群集資料"""
    data = _ensure_data_loaded()
    clusters_in = [
        SummarizeClusterIn(**c) if not isinstance(c, SummarizeClusterIn) else c 
        for c in data.get("clusters", [])
    ]
    clusters = _build_clusters_from_input(clusters_in)
    _fill_cluster_summaries_actions(clusters, data.get("cluster_summaries"))
    
    stats = {
        "cluster_distribution": [
            {"label": c.label, "value": c.size, "color": c.color} 
            for c in clusters
        ],
        "sentiment_distribution": {
            "pos": sum(c.sentiment["pos"] for c in clusters),
            "neu": sum(c.sentiment["neu"] for c in clusters),
            "neg": sum(c.sentiment["neg"] for c in clusters)
        },
        "keyword_frequency": [
            {"keyword": kw, "count": 1} 
            for c in clusters for kw in c.keywords
        ]
    }
    return {
        "clusters": [c.dict() for c in clusters], 
        "statistics": stats
    }

@router.get("/analysis/insights")
async def get_insights_only():
    """僅取得洞察摘要"""
    data = _ensure_data_loaded()
    return {
        "top_insights": data.get("top_insights") or [],
        "overall_summary": data.get("overall_summary", ""),
        "key_findings": [
            cs.get("label") 
            for cs in (data.get("cluster_summaries") or [])
        ]
    }

@router.get("/visualization/{viz_type}/data")
async def get_data_for_visualization(viz_type: VisualizationType):
    """取得特定視覺化類型的數據"""
    data = _ensure_data_loaded()
    clusters_in = [
        SummarizeClusterIn(**c) if not isinstance(c, SummarizeClusterIn) else c 
        for c in data.get("clusters", [])
    ]
    clusters = _build_clusters_from_input(clusters_in)
    _fill_cluster_summaries_actions(clusters, data.get("cluster_summaries"))

    if viz_type == VisualizationType.MINDMAP:
        mermaid = data.get("mermaid", "")
        syntax = mermaid if isinstance(mermaid, str) and mermaid.strip() else "mindmap\n  root((心智圖))"
        return {
            "format": "mermaid", 
            "syntax": syntax, 
            "raw_data": _build_tree_from_mindmap(data.get("mindmap", {}))
        }

    if viz_type == VisualizationType.BAR_CHART:
        return {
            "format": "chart_js",
            "labels": [c.label for c in clusters],
            "datasets": [{
                "label": "需求分布",
                "data": [c.size for c in clusters],
                "backgroundColor": [c.color for c in clusters]
            }]
        }

    if viz_type == VisualizationType.TABLE:
        return {
            "format": "table",
            "headers": ["分類", "比例", "數量", "關鍵詞", "代表訴求", "行動建議"],
            "rows": [
                [
                    c.label,
                    f"{c.size}%",
                    c.count,
                    ", ".join(c.keywords[:3]),
                    c.representatives[0].text if c.representatives else "",
                    c.actions[0].text if c.actions else ""
                ] for c in clusters
            ]
        }

    if viz_type == VisualizationType.PIE_CHART:
        return {
            "format": "mermaid", 
            "syntax": _generate_pie_syntax(clusters)
        }

    raise HTTPException(status_code=400, detail="Unsupported visualization type")