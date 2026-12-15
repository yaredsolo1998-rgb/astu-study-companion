import asyncio
import hashlib
import html
import uuid
from pathlib import Path

import streamlit as st
from llama_index.core.agent.workflow import ToolCall
from llama_index.core.llms import ChatMessage

import db

NOTES_DIR = Path("./Lecture_notes")
MAX_FILES = 5
MAX_MB = 25

TOOL_LABELS = {
    "search_notes": "Searched your notes",
    "make_quiz": "Made a quiz",
    "make_study_plan": "Made a study plan",
}
AVATARS = {"user": "✍️", "assistant": "📖"}
ACTIONS = [
    ("Summarize my notes", "What are the main topics covered in my notes?"),
    ("Quiz me on the main topics", "Quiz me with 5 questions on the main topics in my notes"),
    ("Plan 3 days of study", "Make a 3 day study plan for the main topics in my notes"),
]

st.set_page_config(
    page_title="ASTU Study Companion",
    page_icon="📖",
    initial_sidebar_state="expanded",
)

# ---------- Look: a notebook at night (dark graph paper, pen blue, margin red, highlighter) ----------
CSS = """
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,600;12..96,800&family=Literata:opsz,wght@7..72,400;7..72,600&display=swap');

[data-testid="stAppViewContainer"] {
  background-color: #0E1620;
  background-image:
    linear-gradient(rgba(122,162,255,.06) 1px, transparent 1px),
    linear-gradient(90deg, rgba(122,162,255,.06) 1px, transparent 1px);
  background-size: 26px 26px;
}
[data-testid="stHeader"] { background: transparent; }
footer { visibility: hidden; }
.block-container { max-width: 760px; padding-top: 2.2rem; }

/* cover label */
.cover {
  background: #16212D; border: 1.5px solid #3A4B5C; border-radius: 6px;
  border-left: 6px solid #FF6B5E; padding: 20px 24px 14px 22px; margin-bottom: 1.4rem;
}
.cover-title {
  font-family: 'Bricolage Grotesque', 'Segoe UI', sans-serif; font-weight: 800;
  font-size: 2.6rem; line-height: 1.05; letter-spacing: -0.02em; color: #F2F6F8;
}
.cover-sub { font-family: 'Literata', Georgia, serif; font-size: 1.02rem; color: #A9B8C6; margin: 6px 0 14px; }
.field { display: flex; gap: 14px; align-items: baseline; border-bottom: 1px solid #3A4B5C; padding: 6px 0 4px; }
.field-name { font-weight: 700; color: #7AA2FF; min-width: 58px; }
.field-value { color: #E6EDF3; font-family: 'Literata', Georgia, serif; font-size: .95rem; }

/* headings */
.section-title, .side-title {
  font-family: 'Bricolage Grotesque', 'Segoe UI', sans-serif; font-weight: 800; color: #F2F6F8;
}
.section-title { font-size: 1.5rem; margin: .4rem 0 .4rem; }
.side-title { font-size: 1.25rem; margin: .2rem 0 .3rem; }
.hint { font-family: 'Literata', Georgia, serif; color: #A9B8C6; font-size: .92rem; margin-top: .8rem; }

/* chat */
[data-testid="stChatMessage"] {
  background: #16212D; border: 1px solid #2B3A49; border-left: 4px solid #FF6B5E;
  border-radius: 6px; padding: 14px 18px;
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
  background: transparent; border: none; border-left: 4px solid #7AA2FF; border-radius: 0;
}
[data-testid="stChatMessage"] p, [data-testid="stChatMessage"] li {
  font-family: 'Literata', Georgia, serif; line-height: 1.65; font-size: 1.02rem; color: #E6EDF3;
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) p { color: #9DBBFF; font-weight: 600; }

/* highlighter tags */
.hl {
  display: inline-block; font-size: .85rem; font-weight: 700; color: #14212B; padding: 1px 9px; margin: 4px 8px 0 0;
  background: #FFE066; border-radius: 3px;
}

/* shortcut buttons look like lines on ruled paper */
.stButton > button {
  background: transparent; border: none; border-bottom: 1.5px dashed #5B7288; border-radius: 0;
  padding: .6rem .15rem; font-weight: 600; color: #E6EDF3; justify-content: flex-start; text-align: left;
}
.stButton > button p { text-align: left; }
.stButton > button:hover, .stButton > button:focus-visible {
  background: #FFE066; border-bottom-color: #FFE066; color: #14212B;
}
.stButton > button:hover p, .stButton > button:focus-visible p { color: #14212B; }

/* sidebar and inputs */
[data-testid="stFileUploaderDropzone"] { border: 2px dashed #7AA2FF; border-radius: 8px; background: rgba(122,162,255,.08); }
[data-testid="stChatInput"] { border-radius: 8px; border: 1.5px solid #5B7288; }
[data-testid="stChatInput"]:focus-within { box-shadow: 0 0 0 3px rgba(122,162,255,.4); }
"""
st.markdown("<style>" + CSS + "</style>", unsafe_allow_html=True)

# ---------- One private chat per visitor ----------
sid = st.query_params.get("sid")
if not sid:
    sid = uuid.uuid4().hex
    st.query_params["sid"] = sid
db.init_db()
if "messages" not in st.session_state:
    st.session_state.messages = db.load_messages(sid)  # this visitor's saved chat


@st.cache_resource(show_spinner="Loading the sample notes and the agent...")
def get_sample_agent():
    import agent as agent_module
    import rag_core

    return agent_module.make_agent(rag_core.get_base_index())


def build_upload_agent(files):
    import agent as agent_module
    import rag_core

    index, info = rag_core.build_index_from_files(files)
    return agent_module.make_agent(index), info


async def run_agent(agent, message, history):
    """Run the agent once. Returns (answer, list of tools it used)."""
    handler = agent.run(message, chat_history=history)
    tools_used = []
    async for event in handler.stream_events():
        if isinstance(event, ToolCall):
            tools_used.append(event.tool_name)
    return str(await handler), tools_used


def show_tools(tools):
    if tools:
        chips = "".join(f'<span class="hl">{TOOL_LABELS.get(t, t)}</span>' for t in tools)
        st.markdown(chips, unsafe_allow_html=True)


def names_label(names):
    names = list(names)
    if not names:
        return "Sample notes"
    label = ", ".join(names[:3])
    return label + (f" and {len(names) - 3} more" if len(names) > 3 else "")


def quick_actions(place):
    for i, (label, prompt) in enumerate(ACTIONS):
        if st.button(label, key=f"qa_{place}_{i}", use_container_width=True):
            st.session_state.queued = prompt
            st.rerun()


# ---------- Sidebar: upload and shortcuts ----------
with st.sidebar:
    st.markdown('<div class="side-title">Your notes</div>', unsafe_allow_html=True)
    uploads = st.file_uploader(
        "Upload your own PDFs or .txt notes",
        type=["pdf", "txt"],
        accept_multiple_files=True,
        help=f"Up to {MAX_FILES} files, {MAX_MB} MB each. Your files stay private to you.",
    )

    files = {}
    if uploads:
        if len(uploads) > MAX_FILES:
            st.warning(f"Only the first {MAX_FILES} files are used.")
        for f in uploads[:MAX_FILES]:
            data = f.getvalue()
            if len(data) > MAX_MB * 1024 * 1024:
                st.warning(f"{f.name} is larger than {MAX_MB} MB and was skipped.")
            else:
                files[f.name] = data

    if files:
        sig = tuple(sorted((n, hashlib.md5(d).hexdigest()) for n, d in files.items()))
        if st.session_state.get("upload_sig") != sig:
            with st.spinner("Reading and indexing your files..."):
                try:
                    agent, info = build_upload_agent(files)
                    st.session_state.upload_agent = agent
                    st.session_state.upload_info = info
                    st.session_state.upload_error = None
                except Exception as e:
                    st.session_state.upload_agent = None
                    st.session_state.upload_info = None
                    st.session_state.upload_error = str(e)
                st.session_state.upload_sig = sig
    else:
        for key in ("upload_sig", "upload_agent", "upload_info", "upload_error"):
            st.session_state.pop(key, None)

    agent = st.session_state.get("upload_agent")
    if agent is not None:
        info = st.session_state.upload_info
        notes_label = names_label(files.keys())
        st.caption(f"Reading your files: {info['documents']} pages, {info['chunks']} chunks.")
        if info["truncated"]:
            st.warning("Your files are large, so only the first part was indexed.")
    else:
        if st.session_state.get("upload_error"):
            st.error(f"Could not read your files: {st.session_state.upload_error}")
        agent = get_sample_agent()
        notes_label = names_label(
            sorted(f.name for f in NOTES_DIR.iterdir()) if NOTES_DIR.exists() else []
        )
        st.caption("Reading the sample notes. Upload your own files above to use them instead.")

    if st.session_state.messages:
        st.markdown('<div class="side-title">Shortcuts</div>', unsafe_allow_html=True)
        quick_actions("side")
        if st.button("Clear this chat", key="clear_chat", use_container_width=True):
            st.session_state.messages = []
            db.clear_messages(sid)
            st.rerun()

# ---------- Cover label ----------
st.markdown(
    '<div class="cover">'
    '<div class="cover-title">Study Companion</div>'
    '<div class="cover-sub">Ask your notes. Every answer comes with the page number.</div>'
    f'<div class="field"><span class="field-name">Notes</span><span class="field-value">{html.escape(notes_label)}</span></div>'
    '<div class="field"><span class="field-name">Can do</span><span class="field-value">answer questions, write quizzes, plan your study days</span></div>'
    "</div>",
    unsafe_allow_html=True,
)

# ---------- Chat ----------
typed = st.chat_input("Ask a question about your notes...")
question = st.session_state.pop("queued", None) or typed

if not st.session_state.messages and not question:
    st.markdown('<div class="section-title">Where do you want to start?</div>', unsafe_allow_html=True)
    quick_actions("main")
    st.markdown(
        '<div class="hint">Or type your own question below. To study from your own PDFs, add them in the sidebar.</div>',
        unsafe_allow_html=True,
    )

for m in st.session_state.messages:
    with st.chat_message(m["role"], avatar=AVATARS.get(m["role"])):
        st.markdown(m["content"])
        show_tools(m.get("tools"))

if question:
    history = [
        ChatMessage(role=m["role"], content=m["content"])
        for m in st.session_state.messages[-10:]  # last 10 messages as memory
    ]
    st.session_state.messages.append({"role": "user", "content": question})
    db.save_message(sid, "user", question)
    with st.chat_message("user", avatar=AVATARS["user"]):
        st.markdown(question)

    with st.chat_message("assistant", avatar=AVATARS["assistant"]):
        with st.spinner("Reading your notes..."):
            failed = False
            try:
                answer, tools = asyncio.run(run_agent(agent, question, history))
            except Exception as e:
                answer, tools, failed = f"Something went wrong: {e}", [], True
        st.markdown(answer)
        show_tools(tools)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "tools": tools}
    )
    if not failed:
        db.save_message(sid, "assistant", answer, tools)
    if len(st.session_state.messages) == 2:
        st.rerun()  # first exchange: redraw so the sidebar shortcuts appear