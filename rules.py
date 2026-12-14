# -*- coding: utf-8 -*-
"""数据质量评估 - 程序化硬规则引擎(PPT 用户请求预筛)。

纯本地规则,无 LLM 调用。输入首条 user content 文本,输出:
  - 命中的规则 ID 列表
  - 候选主标签(C1)
  - 是否命中 CKPT(需走 API 抽取内嵌任务)

用法:
  from rules import match_rules, classify
  hits = match_rules(text)
  cand = classify(text)
"""

import re

# (规则ID, 所属类别, 正则模式)
RULES = [
    ("R-CKPT",   "CKPT",  r"^This is an automatically generated checkpoint condensing an earlier span of the conversation to free up context"),
    ("R-EXA",    "占位", r"example\.(com|org|net)"),
    ("R-LOREM",  "占位", r"lorem ipsum"),
    ("R-PLACE",  "占位", r"待补充|待补|XXX{3,}|\[占位\]"),
    ("R-CHAT-1", "闲聊", r"食堂|菜太咸|吃饭|吃面|饺子|土豆"),
    ("R-CHAT-2", "闲聊", r"堵车|堵得慌|堵死|路上堵|早高峰"),
    ("R-CHAT-3", "闲聊", r"天气不错|真热|好冷|下雨|刮风"),
    ("R-CHAT-4", "闲聊", r"追一部剧|老友记|这部剧"),
    ("R-CHAT-5", "闲聊", r"空调不制冷|空调吹出来|打印机坏|卡纸|设备坏"),
    ("R-CHAT-6", "闲聊", r"感冒|没睡好|心慌"),
    ("R-CHAT-7", "闲聊", r"手机快没电|手机没电"),
    ("R-CHAT-8", "闲聊", r"刚开完.{0,4}会|开了一个很长的会|长会"),
    ("R-CHAT-9", "闲聊", r"周末.{0,6}(转转|走走|出去)|想出去走走"),
    ("R-EMO-1",  "情绪", r"(?<!麻)烦|恼火|气死|离谱|服了|破版式|破格式"),
    ("R-EMO-2",  "情绪", r"明早|今晚|凌晨|明天.{0,3}用|时间不多了|赶紧|就得用|马上要"),
    ("R-FUZZY-1","模糊", r"看着不对劲|不太对劲|不对劲"),
    ("R-FUZZY-2","模糊", r"弄一下|弄好|弄弄|弄舒服|收拾下|顺一顺|理顺"),
    ("R-FUZZY-3","模糊", r"你看着办|你看着来|你定|你判断|随意"),
]

# 编译缓存
_COMPILED = [(rid, cat, re.compile(pat, re.IGNORECASE)) for rid, cat, pat in RULES]

# 规则命中多个类别时，按此顺序选择候选主标签。
C1_PRIORITY = ["闲聊", "模糊", "占位", "情绪", "冗余", "CKPT", "OK", "其他"]

_CKPT_ID = "R-CKPT"
_CKPT_PREFIX = "This is an automatically generated checkpoint condensing an earlier span of the conversation to free up context"


_RE_SENDER_JSON = re.compile(r"Sender \(untrusted metadata\):.*?```(?:json)?\s*\{.*?\}\s*```", re.S)


def strip_wrappers(text):
    """剥离轨迹侧常见的包装前缀,得到近似原始用户指令(仅用于规则命中判定)。
    返回剥离已知包装后的文本。"""
    if text is None:
        return ""
    t = text.strip()
    if t.startswith("[HARNESS_SESSION_ASSIGNMENT]"):
        t = t[len("[HARNESS_SESSION_ASSIGNMENT]"):]
    cut = t.find("[HARNESS_VERIFIED_STATE]")
    if cut != -1:
        t = t[:cut]
    t = _RE_SENDER_JSON.sub("", t)
    return t.strip()


def match_rules(text):
    """返回命中的规则 ID 列表(去重,按 RULES 顺序)。"""
    t = strip_wrappers(text or "")
    hits = []
    for rid, cat, rx in _COMPILED:
        if rx.search(t):
            hits.append(rid)
    return hits


def classify(text):
    """按候选标签优先级给出候选主标签与命中信息。
    返回 dict:{label, rules, is_ckpt, stripped}。"""
    t = strip_wrappers(text or "")
    stripped = t
    if not t.strip() or len(t.strip()) < 5:
        return {"label": "其他", "rules": ["R-EMPTY"], "is_ckpt": False, "stripped": stripped}
    if t.startswith(_CKPT_PREFIX):
        return {"label": "CKPT", "rules": ["R-CKPT"], "is_ckpt": True, "stripped": stripped}
    hits = match_rules(t)
    cands = []
    for rid in hits:
        for _rid, _cat, _ in _COMPILED:
            if _rid == rid:
                cands.append(_cat)
                break
    # 去重并保序(cands 按 RULES 定义顺序,但需按 C1_PRIORITY 取主标签)
    seen = []
    for c in cands:
        if c not in seen:
            seen.append(c)
    label = None
    for pri in C1_PRIORITY:
        if pri in seen:
            label = pri
            break
    if label is None:
        label = "OK"
    return {"label": label, "rules": hits, "is_ckpt": False, "stripped": stripped}
