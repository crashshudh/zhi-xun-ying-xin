# -*- coding: utf-8 -*-
"""智询迎新 · 检索问答引擎（仅依赖 Python 标准库）。

职责：意图识别 → 知识库检索 → 抽取式作答（强制附引用）→ 工具调用（表格/入口）
      → 低置信度 / 超范围 / 敏感事项兜底转人工。

用法：
    python qa_engine.py --project <项目目录> --query "报到要带什么"
    python qa_engine.py --project <项目目录> --query "怎么转团关系" --json
    python qa_engine.py --project <项目目录> --calibrate queries.txt

设计原则：回答只由知识库原文拼装，不做生成式补全，因此不会虚构政策。
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

# --------------------------------------------------------------------------
# 默认配置（可被项目 config.json 覆盖）
# --------------------------------------------------------------------------

DEFAULT_CONFIG: dict[str, Any] = {
    "college": "XX学院",
    "cohort": "2026 级",
    "kb_dir": "knowledge",
    "forms_manifest": "forms/manifest.json",
    "entries_file": "entries.json",
    "followups_file": "followups.json",
    "synonyms_file": "synonyms.json",
    "threshold": 0.75,          # 低于此值 → 低置信度兜底
    "out_of_scope_below": 0.35,  # 低于此值 → 判定超范围
    "top_k": 3,
    "max_excerpt_chars": 240,
    "human_channel": {
        "label": "学院学生工作办公室（迎新咨询窗口）",
        "phone": "0000-0000000",
        "office": "行政楼 101 室",
        "hours": "工作日 8:30–11:30 / 14:00–17:00",
    },
}

# 敏感事项：命中即不自动作答，只给制度摘录 + 强制转人工
SENSITIVE_TERMS = [
    "退学", "休学", "复学", "处分", "记过", "警告处", "开除", "勒令",
    "学籍处理", "转专业", "降级", "留级", "作弊", "违纪", "处分决定",
    "心理危机", "自杀", "自伤", "抑郁", "打架", "校园贷", "投诉", "举报",
    "退费", "申诉",
]

# 问句中的功能词，参与分词但不计入检索权重
STOP_TOKENS = set(
    "的 了 吗 呢 吧 啊 呀 是 在 有 和 与 或 及 我 你 他 她 它 们 这 那 请问 谢谢 "
    "什么 怎么 怎样 如何 哪些 多少 是否 可以 需不需要 需要 一个 以及 还是 就是 "
    "因为 所以 如果 但是 请问一下 一下 麻烦 想问 问下 咨询 关于 一般 通常 应该 要 会 能".split()
)

_FORM_PAT = re.compile(r"表格|表单|申请表|登记表|下载|模板|附件|审批表|承诺书|证明|文件打印|一式")
_ENTRY_PAT = re.compile(r"入口|系统|网站|网址|链接|平台|网上|线上|官网|公众号")
_HUMAN_PAT = re.compile(r"转人工|人工|找老师|辅导员|班主任|电话|联系谁|找谁|窗口|办公室")
_GUIDE_PAT = re.compile(r"怎么办|怎么办理|流程|步骤|多久|什么时候|材料|带什么|需要带|提交|盖章|签字")

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_ASCII_RE = re.compile(r"[a-z0-9]+")

# 四项加权和的现实可达上限（BM25 归一化项一般到不了 1），用它把分数拉回 0–1
# 便于把阈值定在 0.75 这种直观位置；改动打分权重时同步重跑 --calibrate。
CONF_CEILING = 0.88

# 置信度四项权重（用 --calibrate 可回归验证，改动后请重跑）
W_COVERAGE = 0.55   # 关键词二字组合覆盖
W_CHAR = 0.20       # 字面覆盖（抗语序改写）
W_SECTION = 0.10    # 小标题命中
W_RELEVANCE = 0.15  # BM25 相关度
SECTION_BONUS = 0.06  # 关键词整段出现在小节标题上
HINT_BONUS = 0.04    # 问法与小节类型对得上（问“怎么”时，“办理方式”类小节加分）

# 问法 → 该优先给哪类小节
QUERY_HINTS: list[tuple[re.Pattern, tuple[str, ...]]] = [
    (re.compile(r"怎么|如何|怎样|流程|步骤|怎么办"), ("流程", "步骤", "办理", "方式", "操作", "申请", "指南")),
    (re.compile(r"什么时候|几号|几点|时间|截止|多久"), ("时间", "日期", "截止", "安排")),
    (re.compile(r"哪里|在哪|地点|窗口|地址|位置"), ("地点", "窗口", "位置", "地址")),
    (re.compile(r"材料|带什么|带啥|准备什么|需要带"), ("材料", "携带", "准备", "清单")),
]


def tokenize(text: str) -> list[str]:
    """中文用单字 + 相邻二字组合，英文/数字用整词。不引入分词依赖。"""
    text = (text or "").lower()
    tokens: list[str] = []
    for m in _ASCII_RE.finditer(text):
        tokens.append(m.group())
    for run in re.findall(r"[\u4e00-\u9fff]+", text):
        chars = [c for c in run]
        for c in chars:
            if c not in STOP_TOKENS:
                tokens.append(c)
        for a, b in zip(chars, chars[1:]):
            bigram = a + b
            if bigram not in STOP_TOKENS:
                tokens.append(bigram)
    return tokens


def term_weight(token: str) -> float:
    """二字组合比单字更有区分度。"""
    return 1.0 if len(token) >= 2 else 0.55


# 英文关键词 → 中文书面用词。英文提问先映射成中文再检索，命中后仍引用中文原文，
# 不生成英文政策文本（避免无出处的翻译导致失真）。
EN2CN: dict[str, str] = {
    "check in": "报到", "check-in": "报到", "checkin": "报到", "arrival": "报到",
    "register": "报到 注册", "registration": "报到 学籍注册",
    "what should i bring": "报到 携带材料", "what to bring": "携带材料",
    "documents": "材料", "materials": "材料 携带",
    "dorm": "宿舍", "dormitory": "宿舍", "accommodation": "住宿",
    "league": "团组织", "youth league": "共青团 团组织关系转接",
    "membership transfer": "团组织关系转接", "transfer": "转接",
    "zhihuiztjj": "智慧团建", "tuanjian": "智慧团建",
    "tuition": "学费 费用", "fee": "费用", "payment": "缴费",
    "student id": "学籍 学生证", "student id card": "学生证",
    "id number": "身份证号", "id card": "身份证", "identity": "身份证 身份",
    "name": "姓名", "name error": "姓名 有误", "name correction": "姓名 更正",
    "wrong name": "姓名 有误", "typo": "有误 错误",
    "form": "表格 申请表", "download": "下载", "application form": "申请表",
    "deadline": "截止 时间", "due": "截止",
    "when": "什么时候", "how long": "多久", "where": "哪里 在哪",
    "office": "办公室", "phone": "电话", "telephone": "电话",
    "contact": "联系", "email": "邮箱", "staff": "老师",
    "human": "转人工", "agent": "人工", "counselor": "辅导员",
    "signature": "签字", "sign": "签字 核实",
    "verify": "核对 校对", "check": "核对 校对", "correct": "校正 更正",
    "apply": "申请", "application": "申请",
    "first semester": "第一学期", "second semester": "第二学期 学籍信息",
    "new student": "新生", "freshman": "新生", "hello": "你好", "hi": "你好",
}


def _translate_en(query: str) -> str:
    """把已知英文关键词替换为中文书面词，仅影响检索与路由，不改变展示原句。"""
    out = query
    for en, cn in sorted(EN2CN.items(), key=lambda kv: -len(kv[0])):
        if re.search(re.escape(en), out, flags=re.IGNORECASE):
            out = re.sub(re.escape(en), f" {cn} ", out, flags=re.IGNORECASE)
    return out


def _is_english(query: str) -> bool:
    """无中文字符且含 3 个以上英文字母 → 视为英文提问，触发双语提示。"""
    if _CJK_RE.search(query):
        return False
    return len(re.findall(r"[a-zA-Z]", query)) >= 3


# --------------------------------------------------------------------------
# 知识库
# --------------------------------------------------------------------------

@dataclass
class Chunk:
    uid: str
    doc_id: str
    title: str
    category: str
    section: str
    text: str
    path: str
    updated: str
    org: str
    next_questions: list[str] = field(default_factory=list)
    demo: bool = False


@dataclass
class Hit:
    chunk: Chunk
    score: float
    coverage: float
    relevance: float
    confidence: float


def _read_frontmatter(raw: str) -> tuple[dict[str, str], str]:
    if not raw.startswith("---"):
        return {}, raw
    parts = raw.split("---", 2)
    if len(parts) < 3:
        return {}, raw
    meta: dict[str, str] = {}
    for line in parts[1].splitlines():
        line = line.strip()
        if not line or line.startswith("#") or ":" not in line:
            continue
        key, value = line.split(":", 1)
        meta[key.strip()] = value.strip().strip('"').strip("'")
    return meta, parts[2]


def _split_long(text: str, limit: int = 420) -> list[str]:
    if len(text) <= limit:
        return [text]
    pieces: list[str] = []
    buf = ""
    for sentence in re.split(r"(?<=[。；;！!？?\n])", text):
        if not sentence.strip():
            continue
        if len(buf) + len(sentence) > limit and buf:
            pieces.append(buf.strip())
            buf = sentence
        else:
            buf += sentence
    if buf.strip():
        pieces.append(buf.strip())
    return pieces


def _strip_watermark(text: str) -> str:
    """去掉文档尾部的 AIGC 标识行，避免被当成知识内容引用。"""
    return "\n".join(
        l for l in text.splitlines()
        if not re.match(r"^\s*>?\s*(AI生成|AIGC)\s*$", l.strip())
    )


def _chunk_markdown(title: str, body: str) -> list[tuple[str, str]]:
    """按 ## / ### 标题切块，返回 (章节路径, 正文)。"""
    sections: list[tuple[str, list[str]]] = []
    current = "概述"
    buf: list[str] = []
    for line in _strip_watermark(body).splitlines():
        m = re.match(r"^(#{1,4})\s+(.*)$", line)
        if m and len(m.group(1)) >= 2:
            if any(x.strip() for x in buf):
                sections.append((current, buf))
            current = m.group(2).strip()
            buf = []
        else:
            if re.match(r"^#\s+", line):
                continue
            buf.append(line)
    if any(x.strip() for x in buf):
        sections.append((current, buf))
    if not sections:
        return [(title, body)]

    out: list[tuple[str, str]] = []
    for name, lines in sections:
        text = "\n".join(lines).strip()
        if not text:
            continue
        for piece in _split_long(text):
            out.append((name, piece))
    return out


class KnowledgeBase:
    def __init__(self, kb_dir: Path):
        self.kb_dir = Path(kb_dir)
        self.chunks: list[Chunk] = []
        self.df: dict[str, int] = {}
        self.tf: list[dict[str, int]] = []
        self.lengths: list[int] = []
        self.avgdl: float = 1.0
        self._load()
        self._index()

    # -- 载入 -------------------------------------------------------------
    def _load(self) -> None:
        if not self.kb_dir.exists():
            return
        for path in sorted(self.kb_dir.rglob("*")):
            if path.suffix.lower() not in {".md", ".txt", ".markdown"} or not path.is_file():
                continue
            raw = path.read_text(encoding="utf-8", errors="ignore")
            meta, body = _read_frontmatter(raw)
            title = meta.get("title") or path.stem
            category = meta.get("category") or path.parent.name
            updated = meta.get("updated", "")
            org = meta.get("org", "")
            demo = str(meta.get("demo", "")).lower() in {"true", "1", "yes"}
            next_qs = [q.strip() for q in meta.get("next", "").split("|") if q.strip()]
            rel = path.relative_to(self.kb_dir.parent).as_posix()
            for i, (section, text) in enumerate(_chunk_markdown(title, body)):
                self.chunks.append(
                    Chunk(
                        uid=f"{path.stem}#{i}",
                        doc_id=path.stem,
                        title=title,
                        category=category,
                        section=section,
                        text=text,
                        path=rel,
                        updated=updated,
                        org=org,
                        next_questions=next_qs,
                        demo=demo,
                    )
                )

    def _index(self) -> None:
        for chunk in self.chunks:
            # 标题与所属章节重复计入，让"绿色通道""学籍证明"这类主题词获得排名权重
            tokens = tokenize(
                f"{chunk.title} {chunk.title} {chunk.section} {chunk.section} {chunk.text}"
            )
            counts: dict[str, int] = {}
            for t in tokens:
                counts[t] = counts.get(t, 0) + 1
            self.tf.append(counts)
            self.lengths.append(max(1, len(tokens)))
            for t in counts:
                self.df[t] = self.df.get(t, 0) + 1
        self.avgdl = sum(self.lengths) / len(self.lengths) if self.lengths else 1.0

    # -- 检索 -------------------------------------------------------------
    def idf(self, token: str) -> float:
        n = len(self.chunks)
        df = self.df.get(token, 0)
        return math.log(1 + (n - df + 0.5) / (df + 0.5)) if n else 0.0

    def _bm25(self, q_tokens: list[str], idx: int, k1: float = 1.5, b: float = 0.75) -> float:
        counts = self.tf[idx]
        dl = self.lengths[idx]
        score = 0.0
        for t in q_tokens:
            tf = counts.get(t, 0)
            if not tf:
                continue
            denom = tf + k1 * (1 - b + b * dl / self.avgdl)
            score += self.idf(t) * tf * (k1 + 1) / denom
        return score

    def _self_score(self, q_tokens: list[str], k1: float = 1.5) -> float:
        """查询与自身完全匹配时的 BM25 上限，用于把分数归一化到 0–1。"""
        counts: dict[str, int] = {}
        for t in q_tokens:
            counts[t] = counts.get(t, 0) + 1
        dl = max(1, len(q_tokens))
        score = 0.0
        for t, tf in counts.items():
            denom = tf + k1 * (1 - 0.75 + 0.75 * dl / dl)
            score += self.idf(t) * tf * (k1 + 1) / denom
        return score or 1.0

    def search(self, query: str, top_k: int = 3) -> list[Hit]:
        """置信度 = 0.6×关键词语义覆盖 + 0.2×BM25 相关度 + 0.2×字面覆盖。

        关键词语义覆盖只统计"语料里真实出现过的查询二字组合"，
        因此把「要带什么」这类口语化搭配从分母里摘掉，
        避免同义改写被误判为超范围；同时因为分母不含生造组合，
        真正的超范围问题（如「食堂几点开门」）不会被抬高。
        """
        q_tokens = tokenize(query)
        if not q_tokens or not self.chunks:
            return []

        q_bi = [t for t in dict.fromkeys(q_tokens) if len(t) > 1]
        known_bi = [t for t in q_bi if t in self.df]
        q_chars = {c for c in _CJK_RE.findall(query) if c not in STOP_TOKENS}
        ascii_words = set(_ASCII_RE.findall(query.lower()))
        q_units = q_chars | ascii_words
        self_score = self._self_score(q_tokens)
        denom = sum(self.idf(t) * term_weight(t) for t in known_bi) or 1.0
        # 问句越长，越不能只靠一个词就给出高置信度
        min_required = 2 if len(q_chars) >= 6 else 1

        hits: list[Hit] = []
        for idx, chunk in enumerate(self.chunks):
            score = self._bm25(q_tokens, idx)
            if score <= 0:
                continue
            counts = self.tf[idx]
            chars = set(_CJK_RE.findall(chunk.title + chunk.section + chunk.text))
            matched_bi = [t for t in known_bi if counts.get(t)]

            def _match(b: str) -> float:
                if counts.get(b):
                    return 1.0
                # 二字组合没连着出现，但两个字都在附近（如「团组织关系」对「转团关系」），给部分分
                return 0.4 if (len(b) >= 2 and b[0] in chars and b[-1] in chars) else 0.0

            coverage = (
                sum(self.idf(t) * term_weight(t) * _match(t) for t in known_bi) / denom
                if known_bi else 0.0
            )
            if len(matched_bi) < min_required:
                coverage *= 0.6
            chunk_cjk = set(_CJK_RE.findall(chunk.title + chunk.section + chunk.text))
            chunk_ascii = set(_ASCII_RE.findall(chunk.text.lower()))
            matched = {u for u in q_chars if u in chunk_cjk} | {u for u in ascii_words if u in chunk_ascii}
            char_cov = len(matched) / len(q_units) if q_units else 0.0
            # 小标题命中：问的是"绿色通道"，就该优先给标题为"绿色通道"的段落
            sec_cjk = set(_CJK_RE.findall(chunk.section or chunk.title))
            sec_cov = (len(q_chars & sec_cjk) / len(q_chars)) if q_chars else 0.0
            relevance = min(1.0, score / self_score)
            raw = (
                W_COVERAGE * coverage
                + W_CHAR * char_cov
                + W_SECTION * sec_cov
                + W_RELEVANCE * relevance
            )
            # 查询里的关键词整段出现在小节标题上（问“流程”正好命中“办理流程”），额外加分
            if known_bi and any(len(t) >= 2 and t in (chunk.section or "") for t in known_bi):
                raw += SECTION_BONUS
            section_name = chunk.section or ""
            for pattern, section_words in QUERY_HINTS:
                if pattern.search(query) and any(w in section_name for w in section_words):
                    raw += HINT_BONUS
                    break
            confidence = min(0.99, raw / CONF_CEILING)
            hits.append(Hit(chunk, score, coverage, relevance, confidence))
        hits.sort(key=lambda h: (h.confidence, h.score), reverse=True)
        return hits[:top_k]


# --------------------------------------------------------------------------
# 工具：表格下载与办事入口
# --------------------------------------------------------------------------

def _load_json(path: Path, default: Any) -> Any:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return default


_GENERIC_WORDS = re.compile(
    r"下载|表格|表单|申请表|登记表|审批表|附件|模板|电子版|空表|办事|入口|系统|网站|网址|链接|平台"
    r"|在哪儿|在哪里|在哪|哪里|怎么|如何|我要|我想|需要|一份|哪份|哪个|帮我|找到|找|请|给"
    r"|的|和|与|了|吗|呢|啊|能|可以|一下"
)


def _entity_of(query: str) -> str:
    """剥掉"下载/表格/在哪"这类动作词，留下真正的表格或入口名。"""
    text = _GENERIC_WORDS.sub("", query)
    text = re.sub(r"[\s，。？！、,.?!：:；;]+", "", text)
    return text if len(text) >= 2 else ""


def match_forms(query: str, manifests: list[dict[str, Any]]) -> list[dict[str, Any]]:
    q = query.lower()
    scored: list[tuple[int, dict[str, Any]]] = []
    for item in manifests:
        keywords = item.get("keywords") or [item.get("name", "")]
        score = sum(1 for k in keywords if k and str(k).lower() in q)
        if not score:
            # 名称本身出现在问句里也算命中
            name = str(item.get("name", "")).replace("申请表", "").replace("登记表", "")
            if name and name in q:
                score = 1
        if score:
            scored.append((score, item))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [item for _, item in scored[:3]]


def match_entries(query: str, entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    q = query.lower()
    scored = []
    for item in entries:
        keywords = item.get("keywords") or [item.get("name", "")]
        score = sum(1 for k in keywords if k and str(k).lower() in q)
        if score:
            scored.append((score, item))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [item for _, item in scored[:3]]


# --------------------------------------------------------------------------
# 回答
# --------------------------------------------------------------------------

@dataclass
class Answer:
    intent: str
    status: str            # ok | low_confidence | out_of_scope | escalated
    confidence: float
    answer_md: str
    citations: list[dict[str, Any]] = field(default_factory=list)
    followups: list[str] = field(default_factory=list)
    forms: list[dict[str, Any]] = field(default_factory=list)
    entries: list[dict[str, Any]] = field(default_factory=list)
    human: dict[str, Any] = field(default_factory=dict)
    sensitive_hits: list[str] = field(default_factory=list)
    demo_notice: str = ""
    debug: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "intent": self.intent,
            "status": self.status,
            "confidence": round(self.confidence, 3),
            "answer_md": self.answer_md,
            "citations": self.citations,
            "followups": self.followups,
            "forms": self.forms,
            "entries": self.entries,
            "human": self.human,
            "sensitive_hits": self.sensitive_hits,
            "demo_notice": self.demo_notice,
            "debug": self.debug,
        }


class Assistant:
    def __init__(self, project_dir: str | Path, config: dict[str, Any] | None = None):
        self.root = Path(project_dir).resolve()
        cfg = dict(DEFAULT_CONFIG)
        file_cfg = _load_json(self.root / "config.json", {})
        if isinstance(file_cfg, dict):
            cfg.update({k: v for k, v in file_cfg.items() if v not in (None, "")})
        if config:
            cfg.update(config)
        self.cfg = cfg
        kb_path = Path(cfg["kb_dir"])
        if not kb_path.is_absolute():
            kb_path = self.root / kb_path
        self.kb = KnowledgeBase(kb_path)
        self.forms = _load_json(self.root / cfg["forms_manifest"], []) or []
        self.entries = _load_json(self.root / cfg["entries_file"], []) or []
        self.followups_map = _load_json(self.root / cfg["followups_file"], {}) or {}
        self.synonyms = _load_json(self.root / cfg["synonyms_file"], {}) or {}
        self.demo_mode = any(c.demo for c in self.kb.chunks)

    # -- 意图 -------------------------------------------------------------
    def route(self, query: str) -> tuple[str, list[str]]:
        hits = [t for t in SENSITIVE_TERMS if t in query]
        if hits:
            return "human", hits
        if _HUMAN_PAT.search(query):
            return "human", []
        if _FORM_PAT.search(query):
            return "form", []
        if _ENTRY_PAT.search(query):
            return "entry", []
        if _GUIDE_PAT.search(query):
            return "qa", []
        return "qa", []

    # -- 摘录 -------------------------------------------------------------
    def _excerpt(self, hit: Hit, query: str, limit: int) -> str:
        # 保留原有换行（材料清单、步骤分行），只收拾多余空白
        raw = hit.chunk.text.replace("\r", "")
        raw = re.sub(r"[ \t]+", " ", raw)
        raw = re.sub(r"\n{3,}", "\n\n", raw).strip()
        text = raw
        if len(text) <= limit:
            return text.replace("\n", "  \n")
        # 超长时段落按句打分，只留与问题相关的句子
        text = re.sub(r"\n+", " ", text)
        q_tokens = [t for t in tokenize(query) if len(t) >= 2]
        sentences = [s.strip() for s in re.split(r"(?<=[。；;！!？?])", text) if s.strip()]
        scored = []
        for i, s in enumerate(sentences):
            s_tokens = set(tokenize(s))
            score = sum(1 for t in q_tokens if t in s_tokens)
            scored.append((score, -i, s))
        scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
        picked: list[tuple[int, str]] = []
        for score, neg_i, s in scored:
            if len("".join(p[1] for p in picked)) + len(s) > limit and picked:
                continue
            picked.append((-neg_i, s))
            if len("".join(p[1] for p in picked)) >= limit * 0.7:
                break
        picked.sort(key=lambda x: x[0])
        return "".join(p[1] for p in picked) or text[:limit] + "…"

    def _cite(self, chunk: Chunk) -> dict[str, Any]:
        bits = [f"《{chunk.title}》"]
        if chunk.section and chunk.section != chunk.title:
            bits.append(f"· {chunk.section}")
        return {
            "title": chunk.title,
            "section": chunk.section,
            "path": chunk.path,
            "updated": chunk.updated,
            "org": chunk.org,
            "label": " ".join(bits),
        }

    def _followups(self, hits: list[Hit], query: str) -> list[str]:
        out: list[str] = []
        for hit in hits[:1]:
            out.extend(hit.chunk.next_questions)
        for key, items in self.followups_map.items():
            if key and key in query and isinstance(items, list):
                out.extend([str(x) for x in items])
        seed = ["报到要带什么", "学籍办理怎么走", "怎么转团关系", "有哪些表格可以下载"]
        for s in seed:
            if s not in out and s != query:
                out.append(s)
        seen, uniq = set(), []
        query_norm = query.strip().rstrip("？?。.！!")
        q_tokens = set(tokenize(query))
        for q in out:
            key = q.strip().rstrip("？?。.！!")
            if not key or key == query_norm or key in seen:
                continue
            # 与刚问过的问题高度相似的不再推，避免“你已经答过了”
            s_tokens = set(tokenize(q))
            union = len(q_tokens | s_tokens) or 1
            if len(q_tokens & s_tokens) / union > 0.55:
                continue
            seen.add(key)
            uniq.append(q)
        return uniq[:4]

    @staticmethod
    def _human_block(cfg: dict[str, Any]) -> dict[str, Any]:
        return dict(cfg["human_channel"])

    @staticmethod
    def _human_line(h: dict[str, Any]) -> str:
        parts = [f"**{h.get('label', '学生工作办公室')}**"]
        if h.get("phone"):
            parts.append(f"电话 {h['phone']}")
        if h.get("office"):
            parts.append(f"地点 {h['office']}")
        if h.get("hours"):
            parts.append(f"时间 {h['hours']}")
        return "；".join(parts)

    def _expand(self, query: str) -> str:
        """把新生的口语说法映射回文件里的书面用词，只影响检索，不改变原问句。"""
        extra: list[str] = []
        for key, aliases in self.synonyms.items():
            if key and key in query and isinstance(aliases, list):
                extra.extend(str(a) for a in aliases if str(a) not in query)
        return query + (" " + " ".join(extra) if extra else "")

    # -- 主入口 -----------------------------------------------------------
    def ask(self, query: str) -> Answer:
        """英文提问先映射为中文再检索；回答引用中文原文并附双语说明。"""
        original = (query or "").strip()
        translated = _translate_en(original)
        ans = self._ask_core(translated if translated.strip() else original)
        if _is_english(original):
            ans.answer_md = (
                "> 🌐 **This reply quotes the official notice below (in Chinese).** "
                "Answers are cited from source documents only — no guesswork.\n"
                "> 本回答引用学院官方通知原文（中文），不生成英文政策文本；"
                "如需英文协助，请使用页面顶部人工通道。\n\n" + ans.answer_md
            )
        return ans

    # -- 提问日志与热门问题（云端免费容器重启会清空，导出 CSV 可留存） ------
    def _log_path(self) -> Path:
        return self.root / "data" / "questions_log.json"

    def log_question(self, query: str, status: str = "", confidence: float = 0.0) -> None:
        """追加一条提问记录；日志失败不影响问答。"""
        try:
            path = self._log_path()
            path.parent.mkdir(parents=True, exist_ok=True)
            try:
                logs = json.loads(path.read_text(encoding="utf-8"))
                if not isinstance(logs, list):
                    logs = []
            except Exception:
                logs = []
            logs.append({
                "q": (query or "").strip()[:80],
                "status": status,
                "conf": round(float(confidence or 0.0), 3),
                "t": time.strftime("%Y-%m-%d %H:%M:%S"),
            })
            logs = logs[-2000:]
            path.write_text(json.dumps(logs, ensure_ascii=False), encoding="utf-8")
        except Exception:
            pass

    def hot_questions(self, top_n: int = 6, days: int = 30, min_count: int = 2) -> list[dict]:
        """近期提问频次 Top N，供页面渲染“同学都在问”。"""
        try:
            logs = json.loads(self._log_path().read_text(encoding="utf-8"))
        except Exception:
            return []
        cut = time.strftime("%Y-%m-%d", time.localtime(time.time() - days * 86400))
        counter: dict[str, dict] = {}
        for it in logs:
            t = str(it.get("t", ""))
            if t[:10] < cut:
                continue
            q = str(it.get("q", "")).strip()
            if not q:
                continue
            d = counter.setdefault(q, {"q": q, "n": 0})
            d["n"] += 1
        ranked = sorted(counter.values(), key=lambda d: (-d["n"], d["q"]))
        return [d for d in ranked if d["n"] >= min_count][:top_n]

    def question_stats(self) -> dict[str, int]:
        """累计提问数与自动解答数，供侧栏展示。"""
        try:
            logs = json.loads(self._log_path().read_text(encoding="utf-8"))
        except Exception:
            logs = []
        total = len(logs)
        resolved = sum(1 for it in logs if it.get("status") == "ok")
        return {"total": total, "resolved": resolved, "escalated": total - resolved}

    def export_log_csv(self) -> str:
        """导出提问日志 CSV，供学院留存与分析。"""
        try:
            logs = json.loads(self._log_path().read_text(encoding="utf-8"))
        except Exception:
            logs = []
        lines = ["时间,问题,状态,置信度"]
        for it in logs:
            q = str(it.get("q", "")).replace(",", "，").replace('"', "'")
            lines.append(f"{it.get('t', '')},{q},{it.get('status', '')},{it.get('conf', '')}")
        return "\n".join(lines)

    def _ask_core(self, query: str) -> Answer:
        query = (query or "").strip()
        cfg = self.cfg
        intent, sensitive_hits = self.route(query)
        threshold = float(cfg["threshold"])
        floor = float(cfg["out_of_scope_below"])
        hits = self.kb.search(self._expand(query), int(cfg["top_k"]))
        best = hits[0] if hits else None
        confidence = best.confidence if best else 0.0
        human = self._human_block(cfg)
        demo_notice = (
            "当前为示例知识库，内容仅供演示，请替换为学院正式发布的通知文件。"
            if self.demo_mode else ""
        )

        # 1) 敏感事项：不自动作答
        if sensitive_hits:
            excerpt = ""
            citations: list[dict[str, Any]] = []
            if best and confidence >= threshold:
                excerpt = (
                    f"> 制度摘录（仅供参考，不构成处理意见）：{self._excerpt(best, query, int(cfg['max_excerpt_chars']))}\n\n"
                )
                citations = [dict(self._cite(best.chunk), index=1)]
            answer_md = (
                "这个问题涉及学籍处理或纪律处分等个人重大事项，需要由学院老师当面核实情况后答复，"
                "我不能代为解释或承诺结果。\n\n"
                f"{excerpt}"
                f"请通过人工通道沟通：{self._human_line(human)}。"
                "如方便，请先准备学号、姓名和事情经过简述，便于老师快速处理。"
            )
            return Answer(
                intent="human", status="escalated", confidence=confidence,
                answer_md=answer_md, citations=citations,
                followups=[], human=human, sensitive_hits=sensitive_hits,
                demo_notice=demo_notice,
                debug=[{"chunk": h.chunk.uid, "confidence": round(h.confidence, 3)} for h in hits],
            )

        # 2) 主动要求转人工：仅当知识库给不出可靠答案时才直接给人工通道。
        #    问句里带“辅导员/班主任/联系谁”等字眼、但库里明显有答案
        #    （如“校对表需要班主任签字吗”）时，落到下方知识问答按原文作答。
        if intent == "human" and not (best and confidence >= threshold):
            answer_md = (
                f"好的，我把人工通道放在这里：{self._human_line(human)}。\n\n"
                "联系时说明「新生 + 姓名 + 想咨询的事项」，老师能更快定位你的问题。"
            )
            return Answer(
                intent="human", status="escalated", confidence=confidence,
                answer_md=answer_md, human=human, demo_notice=demo_notice,
                followups=self._followups(hits, query),
            )

        # 3) 表格下载 / 办事入口
        if intent in {"form", "entry"}:
            forms = match_forms(query, self.forms) if intent == "form" else []
            entries = match_entries(query, self.entries) if intent == "entry" else []
            entity = _entity_of(query)
            body = ""
            citations: list[dict[str, Any]] = []

            if intent == "form" and not forms:
                if entity:
                    # 问的是具体某张表，却没有登记 → 说清楚，别硬塞
                    answer_md = (
                        f"知识库里没有登记「{entity}」相关的表格，可能是名称不一样。\n\n"
                        f"请先问人工确认表格名称：{self._human_line(human)}。\n\n"
                        + (f"目前可下载的是：{'、'.join(f.get('name', '') for f in self.forms[:4])}"
                           if self.forms else "")
                    )
                    status = "low_confidence"
                else:
                    # 只说了"下载表格"，就给常用表格目录
                    forms = self.forms[:4]
                    answer_md = "常下载的表格都在下面，点卡片直接下载。也可以说说用途，我帮你挑。\n\n" + body
                    status = "ok"
            elif intent == "entry" and not entries:
                if entity:
                    answer_md = (
                        f"没有找到「{entity}」对应的办事入口，可能是名称不同。\n\n"
                        f"可以问人工确认：{self._human_line(human)}。"
                    )
                    status = "low_confidence"
                else:
                    entries = self.entries[:4]
                    answer_md = "常用办事入口都在下面，点按钮直接进。办理时间以系统内公告为准。\n\n" + body
                    status = "ok"
            elif forms:
                # 找到了具体表格：把办理要求一并给出，办理要求以原文为准
                if entity and best is not None and confidence >= threshold:
                    body = self._excerpt(best, query, int(cfg["max_excerpt_chars"])) + "\n\n"
                    citations = [dict(self._cite(best.chunk), index=1)]
                names = "、".join(f"《{f.get('name', '')}》" for f in forms)
                answer_md = f"已为你找到可下载的表格：{names}。点击下方卡片直接下载。\n\n{body}"
                if body:
                    answer_md += "完整办理要求见下方出处原文。"
                status = "ok"
            else:
                answer_md = "入口已经给你找好了，见下方按钮。办理时间以系统内公告为准。\n\n" + body
                status = "ok"
            return Answer(
                intent=intent, status=status,
                confidence=confidence if best else 0.0,
                answer_md=answer_md, citations=citations,
                followups=self._followups(hits, query),
                forms=forms, entries=entries, human=human,
                demo_notice=demo_notice,
                debug=[{"chunk": h.chunk.uid, "confidence": round(h.confidence, 3)} for h in hits],
            )

        # 4) 知识问答
        if not best or confidence < floor:
            answer_md = (
                "这个问题不在我的知识库里，为免误导，我不做猜测。\n\n"
                f"建议直接问：{self._human_line(human)}。"
                "也可以换个说法再问我一次，比如「报到要带什么」「学籍证明怎么开」。"
            )
            return Answer(
                intent="qa", status="out_of_scope", confidence=confidence,
                answer_md=answer_md, human=human, demo_notice=demo_notice,
                followups=self._followups(hits, query),
                debug=[{"chunk": h.chunk.uid, "confidence": round(h.confidence, 3)} for h in hits],
            )

        if confidence < threshold:
            answer_md = (
                "我找到了一份相近的材料，但把握不足，先把原文给你，具体以老师答复为准：\n\n"
                f"{self._excerpt(best, query, int(cfg['max_excerpt_chars']))}\n\n"
                f"如需确认，请联系：{self._human_line(human)}。"
            )
            return Answer(
                intent="qa", status="low_confidence", confidence=confidence,
                answer_md=answer_md,
                citations=[dict(self._cite(best.chunk), index=1)],
                followups=self._followups(hits, query), human=human,
                demo_notice=demo_notice,
                debug=[{"chunk": h.chunk.uid, "confidence": round(h.confidence, 3)} for h in hits],
            )

        # 第一条为主答案；若还有另一个小节的匹配度相近，一并给出，答案更完整
        second_floor = max(threshold - 0.15, 0.65)
        others = [h for h in hits[1:] if h.confidence >= second_floor][:1]
        chosen = [best] + others
        citations = [dict(self._cite(h.chunk), index=i + 1) for i, h in enumerate(chosen)]
        blocks = [
            f"**{i + 1}. 《{h.chunk.title}》· {h.chunk.section}**\n\n"
            f"{self._excerpt(h, query, int(cfg['max_excerpt_chars']))}"
            for i, h in enumerate(chosen)
        ]
        answer_md = "根据知识库检索到以下内容：\n\n" + "\n\n".join(blocks)
        return Answer(
            intent="qa", status="ok", confidence=confidence,
            answer_md=answer_md, citations=citations,
            followups=self._followups(hits, query), human=human,
            demo_notice=demo_notice,
            debug=[{"chunk": h.chunk.uid, "confidence": round(h.confidence, 3)} for h in hits],
        )


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def _print_answer(ans: Answer) -> None:
    print(f"[intent={ans.intent}] [status={ans.status}] [confidence={ans.confidence:.3f}]")
    if ans.demo_notice:
        print(f"! {ans.demo_notice}")
    print(ans.answer_md)
    if ans.citations:
        print("  出处：")
        for c in ans.citations:
            print(f"  [{c['index']}] {c['label']}（{c['path']}{'，更新 ' + c['updated'] if c.get('updated') else ''}）")
    if ans.forms:
        for f in ans.forms:
            print(f"  <form> {f.get('name')} → {f.get('file')}")
    if ans.entries:
        for e in ans.entries:
            print(f"  <entry> {e.get('name')} → {e.get('url')}")
    if ans.followups:
        print("  <followups> " + " / ".join(ans.followups))


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="智询迎新检索问答引擎")
    parser.add_argument("--project", default=".", help="项目根目录（含 config.json / knowledge/）")
    parser.add_argument("--query", help="用户问题")
    parser.add_argument("--json", action="store_true", help="输出 JSON")
    parser.add_argument("--calibrate", help="逐行读取问题文件，打印置信度用于校准阈值")
    parser.add_argument("--top-k", type=int, default=None)
    args = parser.parse_args(list(argv) if argv is not None else None)

    if not args.query and not args.calibrate:
        parser.error("需要 --query 或 --calibrate")

    cfg = {"top_k": args.top_k} if args.top_k else None
    bot = Assistant(args.project, cfg)
    if not bot.kb.chunks:
        print(f"[warn] 知识库为空：{Path(args.project).resolve() / bot.cfg['kb_dir']}", file=sys.stderr)

    if args.calibrate:
        # 「# 开头」是分组注释原样显示；文件尾部可能带平台水印行（AI生成），跳过
        raw_lines = Path(args.calibrate).read_text(encoding="utf-8").splitlines()
        print(f"{'confidence':>10}  {'status':<14} q → 命中段落")
        for line in raw_lines:
            q = line.strip()
            if not q or re.fullmatch(r">?\s*(AI生成|AIGC)\s*", q):
                continue
            if q.startswith("#"):
                print(f"{'':>10}  {'':<14} {q}")
                continue
            a = bot.ask(q)
            top = a.debug[0]["chunk"] if a.debug else "-"
            print(f"{a.confidence:>10.3f}  {a.status:<14} {q} → {top}")
        return 0

    ans = bot.ask(args.query)
    if args.json:
        print(json.dumps(ans.to_dict(), ensure_ascii=False, indent=2))
    else:
        _print_answer(ans)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())