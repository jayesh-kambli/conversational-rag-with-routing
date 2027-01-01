import streamlit as st

ARTICLE_URL = (
    "https://en.wikipedia.org/w/index.php"
    "?title=Indian_Premier_League&oldid=1393118851"
)
LICENSE_URL = "https://creativecommons.org/licenses/by-sa/4.0/"
REPO_URL = "https://github.com/jayesh-kambli/conversational-rag-with-routing"

AVATARS = {
    "user": ":material/person:",
    "assistant": ":material/sports_cricket:",
}

# route: (label, icon, badge colour)
ROUTES = {
    "RAG": ("Checked the article", ":material/menu_book:", "green"),
    "BOTH": ("Checked this chat and the article", ":material/forum:", "green"),
    "HISTORY": ("Answered from this chat", ":material/history:", "blue"),
    "DIRECT": ("No lookup needed", ":material/chat_bubble:", "gray"),
}

# Shown while the answer is being prepared
ROUTE_STEPS = {
    "RAG": "This one needs the article",
    "BOTH": "This one needs the chat and the article",
    "HISTORY": "The answer is already in this chat",
    "DIRECT": "No lookup needed",
}

STARTER_QUESTIONS = [
    "What is the Impact Player rule?",
    "What is the prize money for winning?",
    "Which teams no longer play in the IPL?",
    "How does the player auction work?",
]


def escape_dollars(text):
    # Streamlit treats $...$ as a formula, which garbles amounts like US$2.5 million
    return text.replace("\\$", "$").replace("$", "\\$")


def ask(question):
    st.session_state.pending_question = question


def clear_chat():
    st.session_state.messages = []


def render_sidebar(passage_count):
    with st.sidebar:
        st.button(
            "New chat",
            icon=":material/add:",
            on_click=clear_chat,
            disabled=not st.session_state.messages,
            width="stretch",
        )

        st.subheader("How a decision is made")
        st.markdown(
            "1. **Read the question.** Decide whether it needs the article, "
            "this chat, both or neither.\n"
            "2. **Fill in the gaps.** Turn a follow-up like “how much did they "
            "win?” into a full question.\n"
            f"3. **Search twice.** Look through {passage_count} passages by "
            "meaning and by exact words.\n"
            "4. **Rank and trim.** Merge both lists and drop near-duplicates.\n"
            "5. **Answer.** Use only the passages that are left, and show them."
        )

        st.subheader("Built with")
        st.markdown("Streamlit, OpenAI, ChromaDB, BM25 and RapidFuzz")
        st.link_button(
            "View the code",
            REPO_URL,
            icon=":material/code:",
            width="stretch",
        )

        st.markdown(
            f":small[Source: [Indian Premier League]({ARTICLE_URL}) by Wikipedia "
            f"contributors, [CC BY-SA 4.0]({LICENSE_URL}).]"
        )


def render_header():
    st.title("Third Umpire", anchor=False)
    st.markdown(
        "Let me check the footage before you argue. Ask about the IPL and see "
        "the exact passages behind each answer."
    )


def render_starters():
    st.subheader("Try a question", anchor=False)

    columns = st.columns(2)
    for i, question in enumerate(STARTER_QUESTIONS):
        columns[i % 2].button(
            question,
            key=f"starter_{i}",
            on_click=ask,
            args=(question,),
            width="stretch",
        )


def render_passage(passage):
    with st.container(border=True):
        st.markdown(f"**{escape_dollars(passage['title'])}**")

        details = f"Found by {passage['found_by']}"
        if passage["pages"]:
            label = "Page" if len(passage["pages"]) == 1 else "Pages"
            pages = ", ".join(str(page) for page in passage["pages"])
            details = f"{label} {pages} of the PDF. {details}."
        st.caption(details)

        # Most passages start with their own heading, which is already shown above
        text = passage["text"].removeprefix(passage["title"] + "\n")
        st.markdown(escape_dollars(text))


def render_review(review):
    label, icon, color = ROUTES[review["route"]]
    st.badge(label, icon=icon, color=color)

    if review["route"] not in ("RAG", "BOTH"):
        return

    passages = review["passages"]
    title = f"See the evidence ({len(passages)} passages)"
    if len(passages) == 1:
        title = "See the evidence (1 passage)"

    with st.expander(title, icon=":material/search:"):
        if review["searched_for"] != review["question"]:
            st.markdown(
                f"**Searched for:** {escape_dollars(review['searched_for'])}"
            )

        by_meaning, by_words, used = st.columns(3)
        by_meaning.metric("Matched by meaning", review["meaning_count"])
        by_words.metric("Matched by exact words", review["word_count"])
        used.metric("Kept for the answer", len(passages))

        if passages:
            with st.container(height=420, border=False):
                for passage in passages:
                    render_passage(passage)


def render_message(message):
    with st.chat_message(message["role"], avatar=AVATARS[message["role"]]):
        st.markdown(escape_dollars(message["content"]))
        if message.get("review"):
            render_review(message["review"])
