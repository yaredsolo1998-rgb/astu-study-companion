import asyncio
from pathlib import Path

import streamlit as st
from llama_index.core.agent.workflow import ToolCall
from llama_index.core.llms import ChatMessage

import db

NOTES_DIR = Path("./Lecture_notes")

TOOL_LABELS = {
    "search_notes": "🔎 Searched your notes",
    "make_quiz": "📝 Made a quiz",
    "make_study_plan": "📅 Made a study plan",
}

st.set_page_config(page_title="ASTU Study Companion", page_icon="📚")


@st.cache_resource(show_spinner="Loading your lecture notes and the agent...")
def get_agent():
    import agent as agent_module  # builds/loads the index, creates the agent

    return agent_module.agent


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
        labels = [TOOL_LABELS.get(t, t) for t in tools]
        st.caption("Agent action: " + " · ".join(labels))


# ---------- Sidebar ----------
with st.sidebar:
    st.header("📚 Your notes")
    if NOTES_DIR.exists():
        for f in sorted(NOTES_DIR.iterdir()):
            st.write("•", f.name)

    st.header("Quick actions")
    if st.button("📝 Quiz me on my notes"):
        st.session_state.queued = "Quiz me with 5 questions on the main topics in my notes"
    if st.button("📅 3-day study plan"):
        st.session_state.queued = "Make a 3 day study plan for the main topics in my notes"
    if st.button("📖 Summarize my notes"):
        st.session_state.queued = "What are the main topics covered in my notes?"

    if st.button("Clear chat"):
        st.session_state.messages = []
        db.clear_messages()
        st.rerun()

# ---------- Chat ----------
st.title("ASTU Study Companion")
st.caption("An AI study agent: it searches your notes, makes quizzes and builds study plans.")

agent = get_agent()

db.init_db()
if "messages" not in st.session_state:
    st.session_state.messages = db.load_messages()  # saved chat history

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        show_tools(m.get("tools"))

typed = st.chat_input("Ask a question, or ask for a quiz or study plan...")
question = st.session_state.pop("queued", None) or typed

if question:
    # Conversation memory: send earlier turns along with the new message.
    history = [
        ChatMessage(role=m["role"], content=m["content"])
        for m in st.session_state.messages[-10:]  # last 10 messages as memory
    ]
    st.session_state.messages.append({"role": "user", "content": question})
    db.save_message("user", question)
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Agent is working..."):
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
        db.save_message("assistant", answer, tools)