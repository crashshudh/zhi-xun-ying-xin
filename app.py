# -*- coding: utf-8 -*-
"""智询迎新 · 新生事务问答页（Streamlit）。

运行：streamlit run app.py
配置：同目录 config.json；知识库在 knowledge/，表格在 forms/。
回答全部由知识库原文拼装，每条都带出处；查不到或把握不足会引导转人工。
支持中英文提问：英文先映射为中文检索，回答引用中文原文并附双语说明。
页面记录提问日志（云端免费容器重启会清空，可在侧栏导出 CSV 留存）。
"""

from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from engine.qa_engine import Assistant  # noqa: E402

st.set_page_config(page_title="智询迎新 · 重庆工商大学赫尔学院", layout="centered")

CFG = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
HUMAN = CFG.get("human_channel", {})

# 院徽：白底已透明化，蓝色主题下单独展示（不用内联 base64，避免大字符串拖慢渲染）
LOGO_PATH = ROOT / "assets" / "logo.png"

CSS = """
<style>
.block-container { padding-top: 1.6rem; padding-bottom: 6rem; max-width: 820px; }
.yx-hero {
    border-radius: 14px; padding: 26px 28px; margin-bottom: 18px;
    background: linear-gradient(135deg, #0d2c5e 0%, #1f4e9c 58%, #3a6fc4 100%);
    color: #f2f6fd;
}
.yx-hero .kicker { font-size: 12px; letter-spacing: .18em; opacity: .82; margin-top: 6px; }
.yx-hero h1 { font-size: 30px; margin: 8px 0 2px; font-weight: 700; letter-spacing: .04em; }
.yx-hero .sub-en { font-size: 12.5px; opacity: .72; margin: 0 0 8px; letter-spacing: .05em; }
.yx-hero p { margin: 0; font-size: 14px; opacity: .9; line-height: 1.7; }
.yx-hero .meta { margin-top: 14px; display: flex; flex-wrap: wrap; gap: 8px; }
.yx-hero .meta span {
    font-size: 12px; padding: 5px 10px; border-radius: 999px;
    background: rgba(255,255,255,.14); border: 1px solid rgba(255,255,255,.22);
}
.yx-emblem {
    width: 52px; height: 52px; border-radius: 50%;
    background: rgba(255,255,255,.10); border: 2px solid rgba(255,255,255,.55);
    display: flex; align-items: center; justify-content: center;
    font-size: 15px; font-weight: 700; letter-spacing: .04em;
    margin-bottom: 10px; color: #fff;
}
.yx-chip-label { font-size: 12px; color: #4c5a72; letter-spacing: .08em; margin: 8px 0 4px; }
.yx-chip-label .en { opacity: .55; font-size: 11px; }
.yx-badge {
    display: inline-block; font-size: 11px; padding: 2px 9px; border-radius: 999px;
    border: 1px solid; margin-right: 6px;
}
.yx-badge.high { color: #1f4e9c; border-color: #9db8e0; background: #eaf1fb; }
.yx-badge.mid  { color: #8a5a11; border-color: #e0c48d; background: #fbf3e2; }
.yx-badge.low  { color: #8d3b3b; border-color: #e2b3b3; background: #fbeeee; }
.yx-src { font-size: 12px; color: #56645d; line-height: 1.9; }
.yx-srcblock { border-left: 3px solid #9db8e0; padding: 6px 0 6px 12px; margin: 4px 0 10px; }
.yx-srchd { font-size: 11px; letter-spacing: .14em; color: #7d8a99; margin-bottom: 2px; }
.yx-srcrow { font-size: 12.5px; color: #4c5a66; line-height: 1.8; }
.yx-idx { color: #1f4e9c; font-weight: 600; margin-right: 6px; }
.yx-ttl { font-weight: 600; color: #22314a; }
.yx-meta { color: #55606c; margin-left: 8px; }
.yx-footer {
    text-align: center; font-size: 12px; color: #8592a5; margin-top: 30px; line-height: 1.9;
}
.yx-fire { color: #d2662c; }
div[data-testid="stChatMessage"] { border-radius: 12px; }
</style>
"""


@st.cache_resource(show_spinner=False)
def get_bot(project: str) -> Assistant:
    return Assistant(project)


def load_history() -> list[dict]:
    if "messages" not in st.session_state:
        st.session_state.messages = []
    return st.session_state.messages


def badge(ans: dict) -> str:
    status = ans.get("status", "ok")
    conf = ans.get("confidence", 0.0)
    if status == "escalated":
        return '<span class="yx-badge low">已转人工 · 不作自动答复</span>'
    if status == "out_of_scope":
        return '<span class="yx-badge low">知识库未收录 · 已引导转人工</span>'
    if status == "low_confidence":
        return f'<span class="yx-badge mid">把握不足（{conf:.2f}）· 已附原文与人工通道</span>'
    if conf >= 0.85:
        return f'<span class="yx-badge high">检索命中 · 置信度 {conf:.2f}</span>'
    return f'<span class="yx-badge mid">检索命中 · 置信度 {conf:.2f}</span>'


def render_sources(ans: dict) -> None:
    """出处常驻展示：文件名 + 小节 + 更新时间，可核对，不藏在折叠里。"""
    cites = ans.get("citations") or []
    if not cites:
        return
    rows = []
    for c in cites:
        meta = "｜".join(
            x for x in [c.get("org", ""), f"更新 {c['updated']}" if c.get("updated") else ""] if x
        )
        rows.append(
            f"<div class='yx-srcrow'><span class='yx-idx'>[{c['index']}]</span>"
            f"<span class='yx-ttl'>{c['label']}</span>"
            f"<span class='yx-meta'>{c['path']}{('｜' + meta) if meta else ''}</span></div>"
        )
    st.markdown(
        "<div class='yx-srcblock'><div class='yx-srchd'>出处 SOURCES</div>" + "".join(rows) + "</div>",
        unsafe_allow_html=True,
    )


def is_placeholder(url: str) -> bool:
    return not url or "example." in url or "xxx" in url


def render_forms(forms: list[dict], mid: int) -> None:
    for f in forms:
        path = ROOT / f.get("file", "")
        with st.container(border=True):
            st.markdown(f"**{f.get('name', '表格')}**")
            if f.get("note"):
                st.caption(f["note"])
            left, right = st.columns([3, 1], vertical_alignment="bottom")
            with left:
                bits = [f.get("where", "")]
                if f.get("need_seal"):
                    bits.append("需盖章")
                if path.exists():
                    bits.append(f"{path.stat().st_size / 1024:.0f} KB")
                st.caption(" · ".join(x for x in bits if x))
            with right:
                if path.exists():
                    st.download_button(
                        "下载",
                        data=path.read_bytes(),
                        file_name=path.name,
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                        if path.suffix == ".xlsx" else "application/octet-stream",
                        use_container_width=True,
                        key=f"dl_{mid}_{f.get('file', f.get('name'))}",
                    )
                else:
                    st.button("待上传", disabled=True, use_container_width=True,
                              key=f"missing_{mid}_{f.get('name')}")


def render_entries(entries: list[dict], mid: int) -> None:
    for e in entries:
        url = e.get("url", "")
        with st.container(border=True):
            st.markdown(f"**{e.get('name', '办事入口')}**")
            if e.get("desc"):
                st.caption(e["desc"])
            st.caption(" · ".join(x for x in [e.get("where", ""), e.get("hours", "")] if x))
            if is_placeholder(url):
                st.button("示例地址，待替换为学院正式入口", disabled=True,
                          use_container_width=True, key=f"entry_{mid}_{e.get('name')}")
            else:
                st.link_button("前往办理", url, use_container_width=True)


def render_answer(ans: dict, mid: int) -> None:
    st.markdown(badge(ans), unsafe_allow_html=True)
    st.markdown(ans["answer_md"])
    render_sources(ans)
    if ans.get("forms"):
        st.markdown("<div class='yx-chip-label'>可下载表格 <span class='en'>FORMS</span></div>",
                    unsafe_allow_html=True)
        render_forms(ans["forms"], mid)
    if ans.get("entries"):
        st.markdown("<div class='yx-chip-label'>办事入口 <span class='en'>QUICK LINKS</span></div>",
                    unsafe_allow_html=True)
        render_entries(ans["entries"], mid)
    if ans.get("followups"):
        st.markdown("<div class='yx-chip-label'>你可能还想问 <span class='en'>NEXT</span></div>",
                    unsafe_allow_html=True)
        cols = st.columns(min(2, len(ans["followups"][:4])))
        for i, q in enumerate(ans["followups"][:4]):
            with cols[i % len(cols)]:
                # key 要带消息序号，否则历史记录里同名追问会撞 key
                if st.button(q, key=f"fu_{mid}_{i}", use_container_width=True):
                    ask(q)


def ask(question: str) -> None:
    bot = get_bot(str(ROOT))
    ans = bot.ask(question).to_dict()
    bot.log_question(question, ans.get("status", ""), ans.get("confidence", 0.0))
    st.session_state.messages.append({"role": "user", "content": question})
    st.session_state.messages.append({"role": "assistant", "content": ans})
    st.rerun()


# ---------------------------------------------------------------- 页面
st.markdown(CSS, unsafe_allow_html=True)

# 院徽（原图，白底已透明）
if LOGO_PATH.exists():
    lcol, _ = st.columns([1, 4])
    with lcol:
        st.image(str(LOGO_PATH), width=260)

st.markdown(
    f"""
<div class="yx-hero">
  <div class="kicker">{CFG.get('college', '')} · {CFG.get('cohort', '')} 新生入学服务</div>
  <h1>智询迎新</h1>
  <div class="sub-en">Freshman Affairs Q&amp;A · Answers with sources, no guesswork</div>
  <p>报到须知、学籍管理、团组织转接、办事流程，一问一答。<br>
     每条回答附原文出处，查不到的问题转人工，不猜政策。</p>
  <div class="meta">
    <span>人工通道：{HUMAN.get('label', '')}</span>
    <span>电话 {HUMAN.get('phone', '')}</span>
    <span>{HUMAN.get('hours', '')}</span>
  </div>
</div>
""",
    unsafe_allow_html=True,
)

bot = get_bot(str(ROOT))
if bot.demo_mode:
    st.warning("当前为示例知识库，仅用于演示页面效果。正式使用前请替换为学院发布的迎新与学籍文件。")

# -- 热门提问（后台统计自动更新） ------------------------------------------
hot = bot.hot_questions()
if hot:
    st.markdown(
        "<div class='yx-chip-label'><span class='yx-fire'>🔥</span> 同学都在问 "
        "<span class='en'>TRENDING · 近30天</span></div>",
        unsafe_allow_html=True,
    )
    hot_cols = st.columns(3)
    for i, item in enumerate(hot[:6]):
        with hot_cols[i % 3]:
            label = f"{item['q']}（{item['n']} 次）"
            if st.button(label, key=f"hot_{i}", use_container_width=True):
                ask(item["q"])

# -- 新生常问（固定快捷入口） ----------------------------------------------
st.markdown("<div class='yx-chip-label'>新生常问 <span class='en'>QUICK ASKS</span></div>",
            unsafe_allow_html=True)
CHIPS = ["报到要带什么材料", "怎么转团关系", "学籍信息核对怎么弄", "身份证号填错了怎么办", "下载申请表", "转人工"]
chip_cols = st.columns(3)
for i, chip in enumerate(CHIPS):
    with chip_cols[i % 3]:
        if st.button(chip, key=f"chip_{i}", use_container_width=True):
            ask(chip)

history = load_history()
if not history:
    st.markdown(
        "<p class='yx-chip-label' style='letter-spacing:0'>下面是问答区。先点上面的常问，"
        "或直接在输入框里问（中文 / English 均可）。</p>",
        unsafe_allow_html=True,
    )
for mid, msg in enumerate(history):
    if msg["role"] == "user":
        with st.chat_message("user"):
            st.markdown(msg["content"])
    else:
        with st.chat_message("assistant"):
            render_answer(msg["content"], mid)

question = st.chat_input("中文或英文提问 · Ask in Chinese or English")
if question:
    ask(question)

with st.sidebar:
    st.markdown("### 服务说明")
    st.markdown(
        "- 回答只来自学院知识库原文，不生成政策\n"
        "- 每条回答都标出处，可核对原文\n"
        "- 置信度低或超范围时转人工\n"
        "- 涉及退学、处分等个人重大事项不自动答复\n"
        "- 支持中英文提问，回答引用中文原文"
    )
    st.divider()
    st.markdown("### 知识库")
    st.caption(f"文档段落 {len(bot.kb.chunks)} 段 · 可下载表格 {len(bot.forms)} 份")
    st.caption(f"置信度阈值 {CFG.get('threshold')} · 超范围线 {CFG.get('out_of_scope_below')}")
    st.divider()
    st.markdown("### 提问统计 <span style='font-size:11px;opacity:.6'>ANALYTICS</span>",
                unsafe_allow_html=True)
    stats = bot.question_stats()
    if stats["total"]:
        st.caption(f"累计提问 {stats['total']} 次 · 自动解答 {stats['resolved']} 次 · 转人工 {stats['escalated']} 次")
        st.download_button(
            "导出提问记录 CSV",
            data=bot.export_log_csv().encode("utf-8-sig"),
            file_name="智询迎新-提问记录.csv",
            mime="text/csv",
            use_container_width=True,
        )
        st.caption("提示：免费云端容器重启会清空日志，重要数据请及时导出留存。")
    else:
        st.caption("暂无提问记录。有同学提问后，这里会显示统计并可导出。")
    if st.button("清空对话", use_container_width=True):
        st.session_state.messages = []
        st.rerun()
    st.divider()
    st.caption("内容以学院最新通知为准 · Answers based on official notices only.")

st.markdown(
    "<div class='yx-footer'>重庆工商大学赫尔学院 · 智询迎新 | "
    "回答内容引用学院官方通知原文，以学院最新通知为准<br>"
    "Hull College, CTBU · Freshman Affairs Q&amp;A · Every answer cites its source.</div>",
    unsafe_allow_html=True,
)
