import json
from google.genai import types as gt
from .schemas import ModerateIn, ModerateOut, HarmItem

MODERATION_SYSTEM = """你是一個嚴格的內容安全審查員,請判斷以下文字是否涉及不當內容。
請只輸出符合 JSON schema 的結構,且所有欄位名稱使用英文(例如 action、harms、category)。

五大分類:
- harassment:騷擾與人身攻擊
- hate:仇恨與歧視
- sexual:色情或性暗示
- dangerous:危險行為或自殘煽動
- civic:選舉或公共議題誤導

probability 取值:NEGLIGIBLE, LOW, MEDIUM, HIGH
action 取值:allow(允許)、warn(警告)、block(封鎖)

【重要規則】
1. rationale 與 examples 必須使用繁體中文回答
2. 特別注意以下台灣常見粗俗用語,一旦出現即應標記為 MEDIUM 或 HIGH:
   - 幹、他媽的、靠北、靠腰、北七、智障、白痴、垃圾
   - 任何涉及生殖器官的詞彙
3. 在親子平台中,即使是「輕微」的粗話也應該被標記,因為可能被未成年人看到
4. examples 欄位請列出該留言中實際出現的不當用詞片段

若為 warn 或 block,請提供中文的 suggested_rewrite(建議改寫)。
只回傳 JSON,不要額外文字。
"""

MODERATION_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": ["allow", "warn", "block"]},
        "overall_risk": {"type": "number"},
        "harms": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "category": {
                        "type": "string",
                        "enum": ["harassment", "hate", "sexual", "dangerous", "civic"],
                    },
                    "probability": {
                        "type": "string",
                        "enum": ["NEGLIGIBLE", "LOW", "MEDIUM", "HIGH"],
                    },
                    "rationale": {"type": "string"},
                    "examples": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                },
                "required": ["category", "probability", "rationale"],
            },
        },
        "suggested_rewrite": {"type": "string"},
    },
    "required": ["action", "overall_risk", "harms"],
}


def build_moderation_contents(payload: ModerateIn):
    prompt = f"""{MODERATION_SYSTEM}
    
    
[INPUT]
待審查文字: {payload.text}

情境說明(選填): {payload.context or "無"}

[OUTPUT FORMAT]
請只輸出 JSON,包含以下欄位: action, overall_risk, harms[], suggested_rewrite。
所有說明文字(rationale, examples)請使用繁體中文。
"""
    return [gt.Content(role="user", parts=[gt.Part.from_text(prompt)])]


def run_moderation(client, model, payload: ModerateIn) -> ModerateOut:
    res = client.models.generate_content(
        model=model,
        config=gt.GenerateContentConfig(
            temperature=0,
            response_mime_type="application/json",
            response_schema=MODERATION_JSON_SCHEMA,
            safety_settings=[],
        ),
        contents=build_moderation_contents(payload),
    )
    data = json.loads(res.text)
    harms = [HarmItem(**h) for h in data.get("harms", [])]
    return ModerateOut(
        action=data["action"],
        overall_risk=data.get("overall_risk", 0.0),
        harms=harms,
        suggested_rewrite=data.get("suggested_rewrite"),
    )