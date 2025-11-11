# tagger.py
from __future__ import annotations
from typing import Any, Dict, List, Tuple
import json
from threading import Lock

try:
    from google import genai as genai
    from google.genai.types import GenerateContentConfig
except Exception:
    import google.genai as genai
    from google.genai.types import GenerateContentConfig

from .schemas import TagIn, TagOut, LabelOption, TagCandidate

# ======== 1) Label Bank 定義（支援動態管理） ========
_LABEL_BANK: List[LabelOption] = [
    # topics
    LabelOption(key="topics/親子關係", label="親子關係", group="topics", description="親子互動、教養衝突等"),
    LabelOption(key="topics/學業壓力", label="學業壓力", group="topics", description="課業、考試、作業壓力"),
    LabelOption(key="topics/情緒管理", label="情緒管理", group="topics", description="情緒覺察與調節"),
    LabelOption(key="topics/家庭教育", label="家庭教育", group="topics", description="教養方式、規範與溝通"),
    LabelOption(key="topics/成長發展", label="成長發展", group="topics", description="發展里程碑、身心變化"),

    # emotion
    LabelOption(key="emotion/焦慮", label="焦慮", group="emotion"),
    LabelOption(key="emotion/無助", label="無助", group="emotion"),
    LabelOption(key="emotion/憤怒", label="憤怒", group="emotion"),
    LabelOption(key="emotion/難過", label="難過", group="emotion"),
    LabelOption(key="emotion/鼓勵", label="鼓勵", group="emotion"),
    LabelOption(key="emotion/正向", label="正向", group="emotion"),

    # role
    LabelOption(key="role/家長", label="家長", group="role"),
    LabelOption(key="role/孩子", label="孩子", group="role"),
    LabelOption(key="role/其他", label="其他", group="role"),

    # intent
    LabelOption(key="intent/求助", label="求助", group="intent"),
    LabelOption(key="intent/建議", label="建議", group="intent"),
    LabelOption(key="intent/經驗分享", label="經驗分享", group="intent"),
    LabelOption(key="intent/抱怨", label="抱怨", group="intent"),
]

_BANK_LOCK = Lock()

# ======== 初始化檢查（防止重複標籤） ========
def _validate_bank():
    """檢查 Label Bank 是否有重複的 key"""
    with _BANK_LOCK:
        keys = [f"{b.group}/{b.label}" for b in _LABEL_BANK]
        if len(keys) != len(set(keys)):
            duplicates = [k for k in keys if keys.count(k) > 1]
            raise ValueError(f"Label Bank contains duplicate keys: {set(duplicates)}")

# 啟動時驗證
_validate_bank()

# ======== 動態管理函數 ========
def get_label_bank() -> List[LabelOption]:
    """取得 Label Bank（回傳副本）"""
    with _BANK_LOCK:
        return _LABEL_BANK.copy()

def add_label(label: LabelOption) -> bool:
    """新增標籤到 Label Bank"""
    with _BANK_LOCK:
        # 使用 group/label 組合檢查重複
        key = f"{label.group}/{label.label}"
        if any(f"{l.group}/{l.label}" == key for l in _LABEL_BANK):
            return False
        _LABEL_BANK.append(label)
        return True

def add_labels_batch(labels: List[LabelOption]) -> Dict[str, Any]:
    """批次新增標籤"""
    with _BANK_LOCK:
        added = []
        skipped = []
        existing_keys = {f"{l.group}/{l.label}" for l in _LABEL_BANK}
        
        for label in labels:
            key = f"{label.group}/{label.label}"
            if key in existing_keys:
                skipped.append(label.key)
            else:
                _LABEL_BANK.append(label)
                existing_keys.add(key)
                added.append(label.key)
        
        return {
            "added": added,
            "skipped": skipped,
            "total_added": len(added),
            "total_skipped": len(skipped)
        }

def remove_label(key: str) -> bool:
    """移除標籤"""
    with _BANK_LOCK:
        global _LABEL_BANK
        original_length = len(_LABEL_BANK)
        _LABEL_BANK = [l for l in _LABEL_BANK if l.key != key]
        return len(_LABEL_BANK) < original_length

def update_label(key: str, updated: LabelOption) -> bool:
    """更新標籤"""
    with _BANK_LOCK:
        for i, l in enumerate(_LABEL_BANK):
            if l.key == key:
                _LABEL_BANK[i] = updated
                return True
        return False

# ======== 2) LLM JSON Schema ========
TAG_JSON_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "candidates": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "key": {"type": "string"},
                    "label": {"type": "string"},
                    "group": {"type": "string", "enum": ["topics", "emotion", "role", "intent"]},
                    "confidence": {"type": "number"},
                    "description": {"type": "string"}
                },
                "required": ["key", "label", "group"]
            }
        },
        "reasoning": {"type": "string"}
    },
    "required": ["candidates"]
}

# ======== 3) Prompt ========
def build_tag_prompt(text: str, bank: List[LabelOption], top_k: int, allow_free: bool) -> str:
    bank_by_group: Dict[str, List[str]] = {"topics": [], "emotion": [], "role": [], "intent": []}
    for b in bank:
        bank_by_group[b.group].append(b.label)

    bank_str = (
        f"topics: {', '.join(bank_by_group['topics'])}\n"
        f"emotion: {', '.join(bank_by_group['emotion'])}\n"
        f"role: {', '.join(bank_by_group['role'])}\n"
        f"intent: {', '.join(bank_by_group['intent'])}\n"
    )

    free_text_rule = (
        "你**可以**提出不在清單內的合理新標籤。"
        "若提出新標籤，請務必加上 description 欄位說明其含義，並使用 'group/label' 格式作為 key（例如：'topics/網路成癮'）。"
        if allow_free
        else "你**不可**提出清單外的標籤"
    )
    
    return f"""你是內容標籤助理。請閱讀文章並從下列 Label Bank 中為每個群組挑選最合適的 {top_k} 個候選（可少於 {top_k}）。
{free_text_rule}；若無合適可回傳該群組 0 個。

重要：key 格式必須是 'group/label'（例如：'topics/親子關係', 'emotion/焦慮'）。

請輸出 JSON，欄位為 candidates (list) 與 reasoning (string)。每個 candidate 物件包含：
- key: 'group/label' 格式的字串
- label: 標籤名稱
- group: 群組名稱
- confidence: 0~1 之間的信心分數
- description: 標籤說明（選填，新標籤必填）

[Label Bank]
{bank_str}

[文章]
{text}
"""

# ======== 4) 主流程 ========
def run_tagging(client: "genai.Client", body: TagIn, model_name: str = "gemini-2.0-flash-exp") -> TagOut:
    bank = get_label_bank()
    prompt = build_tag_prompt(
        text=body.text,
        bank=bank,
        top_k=body.top_k_per_group,
        allow_free=body.allow_free_text,
    )

    try:
        res = client.models.generate_content(
            model=model_name,
            config=GenerateContentConfig(
                temperature=0.2,
                response_mime_type="application/json",
                response_schema=TAG_JSON_SCHEMA,
                safety_settings=[],
            ),
            contents=prompt,
        )

        data = json.loads(res.text or "{}")
    except json.JSONDecodeError as e:
        raise ValueError(f"Model returned invalid JSON: {e}")
    except Exception as e:
        raise RuntimeError(f"Tagging failed: {e}")
    
    raw = data.get("candidates", [])
    normalized: List[TagCandidate] = []
    new_labels_detected: List[TagCandidate] = []
    
    # 建立 bank_map：用 group/label 組合做比對
    bank_map = {f"{b.group}/{b.label}": b for b in bank}
    
    for c in raw:
        g = c.get("group")
        lbl = c.get("label")
        
        if not (g and lbl):
            continue
        
        # 統一使用 group/label 格式作為標準 key
        normalized_key = f"{g}/{lbl}"
        
        conf = float(c.get("confidence", 0.0))
        desc = c.get("description")
        
        # 用 group/label 組合檢查是否為新標籤
        is_new = normalized_key not in bank_map
        
        # 若不允許自由標籤，且不在 bank 中就丟棄
        if (not body.allow_free_text) and is_new:
            continue
        
        # 如果是已存在的標籤，優先使用 bank 中的 description
        if not is_new and bank_map[normalized_key].description:
            desc = bank_map[normalized_key].description
        
        candidate = TagCandidate(
            key=normalized_key,
            label=lbl,
            group=g,
            confidence=max(0.0, min(1.0, conf)),
            description=desc,
            is_new=is_new
        )
        normalized.append(candidate)
        
        # 只收集真正的新標籤
        if body.allow_free_text and is_new:
            new_labels_detected.append(candidate)
    
    reasoning = data.get("reasoning")
    return TagOut(
        suggested=normalized,
        bank_snapshot=bank,
        reasoning=reasoning,
        new_labels_detected=new_labels_detected
    )