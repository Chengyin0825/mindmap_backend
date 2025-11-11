from __future__ import annotations
import json
import re
from typing import Any, Dict, List, Optional

try:
    from google import genai as genai
    from google.genai.types import GenerateContentConfig
except Exception:
    import google.genai as genai  
    from google.genai.types import GenerateContentConfig  

from .schemas import SummarizeIn, SummarizeOut
from .schemas import SummarizeThreadIn, SummarizeThreadOut


SUMMARIZE_JSON_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "mindmap": {
            "type": "object",
            "properties": {
                "id": {"type": "string"},
                "label": {"type": "string"},
                "children": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "id": {"type": "string"},
                            "label": {"type": "string"},
                            "children": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "id": {"type": "string"},
                                        "label": {"type": "string"},
                                        "children": {
                                            "type": "array",
                                            "items": {
                                                "type": "object",
                                                "properties": {
                                                    "id": {"type": "string"},
                                                    "label": {"type": "string"},
                                                    "children": {"type": "array", "items": {}}
                                                },
                                                "required": ["id", "label"]
                                            }
                                        }
                                    },
                                    "required": ["id", "label", "children"]
                                }
                            }
                        },
                        "required": ["id", "label", "children"]
                    }
                }
            },
            "required": ["id", "label", "children"]
        },
        "mermaid": {"type": "string"},
        "markmap_md": {"type": "string"},
        "clusters": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "label": {"type": "string"},
                    "size": {"type": "integer"},
                    "keywords": {"type": "array", "items": {"type": "string"}},
                    "representatives": {"type": "array", "items": {"type": "string"}},
                    "sentiment": {"type": "string"},
                    "perspective": {"type": "string"},
                    "actions": {"type": "array", "items": {"type": "string"}}
                },
                "required": ["label", "size", "keywords", "representatives", "sentiment"]
            }
        },
        "overall_summary": {"type": "string"},
        "top_insights": {"type": "array", "items": {"type": "string"}},
        "cluster_summaries": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "label": {"type": "string"},
                    "summary": {"type": "string"},
                    "actions": {"type": "array", "items": {"type": "string"}}
                },
                "required": ["label", "summary"]
            }
        },
        "coverage": {"type": "number"},
        "unclustered": {"type": "array", "items": {"type": "string"}}
    },
    "required": ["mindmap", "mermaid", "markmap_md", "clusters"],
    "additionalProperties": True
}


SUMMARIZE_SYSTEM = """你是一個留言整理與群集的助理。請只輸出 JSON(不要有多餘說明文字)。
任務:
1) 根據輸入留言完成【分群】、【心智圖】與【統整】。
2) 如果未提供 topic,請根據留言自動產生一個 4~8 字的中文主題,作為 mindmap.root 的 label。
3) 分群輸出需包含:label、size、keywords、representatives(2~5 句)、sentiment(positive/negative/neutral)。
   - 代表句不得跨群重複。
   - keywords 盡量用 1~3 字詞。
4) 請輸出 mermaid(mindmap 語法)與 markmap_md(Markdown -> mindmap)。
5) 統整輸出:
   - overall_summary:全體 3~5 句摘要
   - top_insights:5~8 條最重要重點(短句)
   - cluster_summaries:每群 1~2 句摘要,並附 2~3 條可執行 actions(若可能)
6) 請回填 coverage(clusters.size 總和 / 留言總數,四捨五入到小數點二位),並附上 unclustered(未歸類留言原文或 ID 列表)。
務必輸出為合法 JSON,符合 response_schema。
"""


def _clean_comments(raw: List[str]) -> List[str]:
    cleaned = []
    for s in raw:
        if not s:
            continue
        t = str(s).strip()
        if not t:
            continue
        cleaned.append(t)
    # 去重
    dedup = list(dict.fromkeys(cleaned))
    return dedup


def _build_user_prompt(comments: List[str], topic: Optional[str]) -> str:
    lines = []
    if topic:
        lines.append(f"指定主題: {topic}")
    else:
        lines.append("未指定主題(請自動歸納 root 標籤)")
    lines.append("以下是需要分群與統整的留言:")
    for i, c in enumerate(comments, 1):
        lines.append(f"{i}. {c}")
    return "\n".join(lines)


def run_summarize(
    client: "genai.Client",
    comments: List[str],
    topic: Optional[str] = None,
    model: str = "gemini-2.0-flash",
    temperature: float = 0.2
) -> Dict[str, Any]:
    """
    回傳 dict,鍵包含:
    mindmap / mermaid / markmap_md / clusters / overall_summary / top_insights / cluster_summaries / coverage / unclustered
    """
    comments = _clean_comments(comments)
    if not comments:
        return {"error": "No valid comments after cleaning."}

    user_prompt = _build_user_prompt(comments, topic)

    cfg = GenerateContentConfig(
        system_instruction=SUMMARIZE_SYSTEM,
        temperature=temperature,
        safety_settings=[],
        response_mime_type="application/json",
        response_schema=SUMMARIZE_JSON_SCHEMA,
    )

    resp = client.models.generate_content(
        model=model,
        config=cfg,
        contents=[{"role": "user", "parts": [{"text": user_prompt}]}],
    )

    text = resp.text if hasattr(resp, "text") else str(resp)
    try:
        data = json.loads(text)
    except Exception:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            data = json.loads(text[start:end+1])
        else:
            raise ValueError(f"Model returned non-JSON: {text[:200]}")

    _postprocess_coverage_and_unclustered(data, comments)

    data.setdefault("overall_summary", "")
    data.setdefault("top_insights", [])
    data.setdefault("cluster_summaries", [])

    return data


def _postprocess_coverage_and_unclustered(data: Dict[str, Any], comments: List[str]) -> None:
    try:
        if "coverage" in data and "unclustered" in data:
            return

        covered = 0
        seen_reps = set()
        for cl in data.get("clusters", []):
            reps = cl.get("representatives", []) or []
            for r in reps:
                if r not in seen_reps:
                    covered += 1
                    seen_reps.add(r)

        total = len(comments)
        coverage = round(min(1.0, covered / total if total else 0.0), 2)

        unclustered = []
        rep_set = set(seen_reps)
        for c in comments:
            if c not in rep_set:
                unclustered.append(c)

        data.setdefault("coverage", coverage)
        data.setdefault("unclustered", unclustered[: max(0, total - covered)])
    except Exception:
        pass

SUMMARIZE_THREAD_JSON_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "article_key_points": {"type": "array", "items": {"type": "string"}},
        "article_topics": {"type": "array", "items": {"type": "string"}},
        "sensitive_flags": {"type": "array", "items": {"type": "string"}},
        "parent_summary": {
            "type": "object",
            "properties": {
                "role": {"type": "string", "enum": ["parent"]},
                "themes": {"type": "array", "items": {"type": "string"}},
                "sentiment": {
                    "type": "object",
                    "properties": {
                        "positive": {"type": "number"},
                        "neutral": {"type": "number"},
                        "negative": {"type": "number"}
                    }
                },
                "stance": {
                    "type": "object",
                    "properties": {
                        "support": {"type": "number"},
                        "neutral": {"type": "number"},
                        "oppose": {"type": "number"}
                    }
                },
                "representative_quotes": {"type": "array", "items": {"type": "string"}},
                "actionable_suggestions": {"type": "array", "items": {"type": "string"}}
            },
            "required": ["role", "themes"]
        },
        "child_summary": {
            "type": "object",
            "properties": {
                "role": {"type": "string", "enum": ["child"]},
                "themes": {"type": "array", "items": {"type": "string"}},
                "sentiment": {
                    "type": "object",
                    "properties": {
                        "positive": {"type": "number"},
                        "neutral": {"type": "number"},
                        "negative": {"type": "number"}
                    }
                },
                "stance": {
                    "type": "object",
                    "properties": {
                        "support": {"type": "number"},
                        "neutral": {"type": "number"},
                        "oppose": {"type": "number"}
                    }
                },
                "representative_quotes": {"type": "array", "items": {"type": "string"}},
                "actionable_suggestions": {"type": "array", "items": {"type": "string"}}
            },
            "required": ["role", "themes"]
        },
        "consensus": {"type": "array", "items": {"type": "string"}},
        "divergences": {"type": "array", "items": {"type": "string"}},
        "overall_takeaways": {"type": "array", "items": {"type": "string"}},
        "mindmap": {
            "type": "object",
            "properties": {
                "id": {"type": "string"},
                "label": {"type": "string"},
                "children": {"type": "array", "items": {}}
            }
        }
    },
    "required": [
        "article_key_points", "article_topics", "sensitive_flags",
        "parent_summary", "child_summary",
        "consensus", "divergences", "overall_takeaways"
    ]
}

def _sanitize_text(s: str) -> str:
    """去識別化（電話、地址、社群帳號、學校/班級等）"""
    s = re.sub(r'@[\w\._-]+', '某帳號', s)
    s = re.sub(r'\b09\d{8}\b', '某電話', s)
    s = re.sub(r'\b\d{2,4}-\d{3,4}-\d{3,4}\b', '某電話', s)
    s = re.sub(r'(LINE|Line|line)\s*[:：]?\s*\w+', '某通訊帳號', s)
    s = re.sub(r'(國小|國中|高中|大學|幼兒園|小學|中學)[\w\u4e00-\u9fff]*', '某學校', s)
    s = re.sub(r'[A-Za-z0-9\._%+-]+@[A-Za-z0-9\.-]+\.[A-Za-z]{2,}', '某信箱', s)
    return s

def _prepare_payload(p: SummarizeThreadIn) -> Dict[str, Any]:
    # 深拷貝 + 去識別
    article_text = _sanitize_text(p.article_text)
    comments = []
    for c in p.comments:
        comments.append({
            "id": c.id,
            "role": c.role,  # 可能是 None，交給模型補判
            "text": _sanitize_text(c.text)
        })
    return {
        "article_id": p.article_id,
        "article_title": p.article_title,
        "article_text": article_text,
        "comments": comments,
        "locale": p.locale,
        "max_summary_points": p.max_summary_points,
        "include_quotes": p.include_quotes,
        "anonymize_quotes": p.anonymize_quotes
    }

def _build_user_prompt(prepared: Dict[str, Any]) -> str:
    """組合單一 user prompt：先文章、後留言，並要求雙視角輸出"""
    locale = prepared.get("locale", "zh-TW")
    # 指示語言
    lang_hint = {
        "zh-TW": "請用繁體中文作答。",
        "zh-CN": "请用简体中文作答。",
        "en": "Answer in English."
    }.get(locale, "請用繁體中文作答。")

    return f"""{lang_hint}
你是「親子匿名平台」的內容分析助手。請嚴格遵循「先讀文章→再統整留言」流程，並分成「家長視角」與「孩子視角」兩部分輸出。

【文章內容】
標題：{prepared.get("article_title") or "（無）"}
內文：
{prepared["article_text"]}

【留言清單】
（每則包含可能的 role：parent/child/unknown，若缺失請先判定）
{json.dumps(prepared["comments"], ensure_ascii=False)}

【輸出要求】
1) 先根據文章抽出 3–{prepared.get("max_summary_points", 6)} 條「article_key_points」、相關「article_topics」，偵測並列出「sensitive_flags」(如：霸凌/自傷/家暴/性等；可附 LOW/MED/HIGH)。
2) 對留言進行角色歸類（未標示者先判定），再分別輸出：
   - parent_summary / child_summary：
     - themes（3–5 條）
     - sentiment（正/中/負比例；總和=1）
     - stance（support/neutral/oppose；總和=1）
     - representative_quotes（2–4 條；需去識別；unknown 角色不納入）
     - actionable_suggestions（3–5 條，具體可行）
3) 彙整「consensus」（共識 2–5 條）、「divergences」（分歧 2–5 條）與「overall_takeaways」（3–6 條，面向平台引導/安全提醒/資源連結）。
4) 僅輸出符合下述 JSON Schema 的物件，勿加解說文字。
"""

async def run_summarize_thread(
    client,
    model: str,
    payload: SummarizeThreadIn,
    temperature: float = 0.2
) -> SummarizeThreadOut:
    """主流程：先清洗，再呼叫一次模型完成雙視角輸出"""
    prepared = _prepare_payload(payload)

    # 你原本在文件上使用的 GenerateContentConfig 風格
    from google.genai.types import GenerateContentConfig  # 與你原檔一致

    cfg = GenerateContentConfig(
        temperature=temperature,
        response_mime_type="application/json",
        response_schema=SUMMARIZE_THREAD_JSON_SCHEMA
    )

    resp = client.models.generate_content(
        model=model,
        config=cfg,
        contents=[{
            "role": "user",
            "parts": [{"text": _build_user_prompt(prepared)}]
        }]
    )

    # Gemini SDK 的 .text 通常是字串 JSON
    data = json.loads(resp.text)

    # 強制鎖定角色欄位
    if "parent_summary" in data:
        data["parent_summary"]["role"] = "parent"
    if "child_summary" in data:
        data["child_summary"]["role"] = "child"

    return SummarizeThreadOut(**data)