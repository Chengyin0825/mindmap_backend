from __future__ import annotations
from typing import List, Optional, Any, Literal
from pydantic import BaseModel, Field
from pydantic import field_validator

# ==================== Moderation Schemas ====================

HarmCat = Literal["harassment", "hate", "sexual", "dangerous", "civic"]

class ModerateIn(BaseModel):
    text: str
    context: Optional[str] = None

class HarmItem(BaseModel):
    category: HarmCat
    probability: Literal["NEGLIGIBLE", "LOW", "MEDIUM", "HIGH"]
    rationale: str
    examples: List[str] = Field(default_factory=list)

class ModerateOut(BaseModel):
    action: Literal["allow", "warn", "block"]
    overall_risk: float = Field(ge=0, le=10)
    harms: List[HarmItem]
    suggested_rewrite: Optional[str] = None

# ==================== Summarization Schemas ====================

class SummarizeIn(BaseModel):
    comments: List[str] = Field(..., description="欲分群/摘要的留言")
    topic: Optional[str] = Field(None, description="選填,若省略則自動定錨主題")

class MindmapNode(BaseModel):
    id: str
    label: str
    children: List["MindmapNode"] = Field(default_factory=list)

class ClusterItem(BaseModel):
    label: str
    size: int
    keywords: List[str]
    representatives: List[str]
    sentiment: str
    perspective: Optional[str] = None
    actions: Optional[List[str]] = None

class ClusterSummary(BaseModel):
    label: str
    summary: str
    actions: Optional[List[str]] = None

class SummarizeOut(BaseModel):
    mindmap: Any
    mermaid: str
    markmap_md: str
    clusters: List[ClusterItem]
    overall_summary: Optional[str] = None
    top_insights: Optional[List[str]] = None
    cluster_summaries: Optional[List[ClusterSummary]] = None
    coverage: Optional[float] = None
    unclustered: Optional[List[str]] = None

# ==================== Threaded Summarization ====================

class Comment(BaseModel):
    id: Optional[str] = None
    role: Optional[Literal["parent", "child", "unknown"]] = None
    text: str

class RoleSummary(BaseModel):
    role: Literal["parent", "child"]
    themes: List[str] = Field(default_factory=list)
    sentiment: Optional[dict] = None
    stance: Optional[dict] = None
    representative_quotes: List[str] = Field(default_factory=list)
    actionable_suggestions: List[str] = Field(default_factory=list)

class SummarizeThreadIn(BaseModel):
    article_id: Optional[str] = None
    article_title: Optional[str] = None
    article_text: str
    comments: List[Comment]
    locale: Literal["zh-TW", "zh-CN", "en"] = "zh-TW"
    max_summary_points: int = 6
    include_quotes: bool = True
    anonymize_quotes: bool = True

    @field_validator("comments", mode="before")
    @classmethod
    def _coerce_comments(cls, v):
        if isinstance(v, list):
            out = []
            for item in v:
                if isinstance(item, str):
                    out.append({"text": item})
                elif isinstance(item, dict):
                    out.append(item)
                else:
                    raise TypeError("Each comment must be a string or an object with {text,...}.")
            return out
        return v

class SummarizeThreadOut(BaseModel):
    article_key_points: List[str]
    article_topics: List[str]
    sensitive_flags: List[str]
    parent_summary: RoleSummary
    child_summary: RoleSummary
    consensus: List[str]
    divergences: List[str]
    overall_takeaways: List[str]
    mindmap: Optional[Any] = None

# 更新 forward refs
MindmapNode.model_rebuild()

# ==================== Tagging Schemas ====================

class LabelOption(BaseModel):
    key: str
    label: str
    group: Literal["topics", "emotion", "role", "intent"]
    description: Optional[str] = None

class TagCandidate(BaseModel):
    key: str
    label: str
    group: Literal["topics", "emotion", "role", "intent"]
    confidence: float = 0.0
    description: Optional[str] = None
    is_new: bool = False

class TagIn(BaseModel):
    text: str
    top_k_per_group: int = 3
    allow_free_text: bool = False

class TagOut(BaseModel):
    suggested: List[TagCandidate]
    bank_snapshot: List[LabelOption]
    reasoning: Optional[str] = None
    new_labels_detected: List[TagCandidate] = Field(default_factory=list)

# ==================== Recommendation Schemas ====================

class RecommendRecordIn(BaseModel):
    user_id: str
    article_id: str
    event: str = Field(..., description="view|like|comment|share|save|post")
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

# ==================== Post Creation Schemas (新增) ====================

class PostCreateIn(BaseModel):
    """發文請求 Schema"""
    title: str = Field(..., min_length=1, max_length=200)
    content: str = Field(..., min_length=1)
    tags: List[str] = Field(default_factory=list)
    
class PostCreateOut(BaseModel):
    """發文回應 Schema"""
    id: str
    title: str
    content: str
    tags: List[str]
    author_id: str
    created_at: str