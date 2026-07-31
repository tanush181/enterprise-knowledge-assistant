"""
agent_graph.py
---------------
THIS is the LangGraph file - the piece that makes this project "agentic"
instead of just "a RAG script."

Think of it as a flowchart with 3 boxes:

    [ROUTER] --"needs documents"--> [RETRIEVE] --> [ANSWER] --> END
       |
       --"off-topic / small talk"--> [DECLINE] --> END

Every box is called a NODE (a plain Python function).
Every arrow is called an EDGE (a rule for which node runs next).
LangGraph's job is just to run these nodes in the right order based on
the edges - nothing magical, just an explicit, inspectable flow instead
of a black box.

WHY bother with a router at all, instead of always retrieving?
Because a real enterprise assistant should say "I don't have that
information" for irrelevant questions (e.g. "what's the weather today?")
instead of confidently making something up from unrelated document
chunks. That decision - "should I even look at the documents?" - is the
"agent" behavior. This is the exact thing recruiters mean by
"multi-agent" / "agentic" systems.
"""

from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate

from . import config

# ---------------------------------------------------------------------------
# STATE: the "data packet" that gets passed between nodes and updated as it
# flows through the graph. Every node reads from this and writes back to it.
# ---------------------------------------------------------------------------
class GraphState(TypedDict):
    question: str   # the user's original question
    route: str       # decided by the router node: "retrieve" or "decline"
    context: str      # the retrieved document text (filled in by retrieve_node)
    answer: str       # the final answer shown to the user


def get_llm():
    """
    Creates the connection to Gemini. temperature=0 means "give me the most
    consistent, least random answer" - good for factual document Q&A,
    where you don't want a creative/varied answer, you want an accurate one.
    """
    return ChatGoogleGenerativeAI(
        model=config.LLM_MODEL_NAME,
        google_api_key=config.GOOGLE_API_KEY,
        temperature=0,
    )


def build_graph(retriever):
    """
    Builds and compiles the LangGraph. Takes a `retriever` (built in
    rag_pipeline.py from the uploaded documents) so the retrieve_node
    knows WHICH documents to search.

    Returns a compiled graph object with one method you'll actually use:
    graph.invoke({"question": "..."}) -> returns the final state, including
    the answer.
    """
    llm = get_llm()

    # -----------------------------------------------------------------
    # NODE 1: ROUTER
    # Decides: does this question need document lookup, or is it
    # off-topic / small talk? Asks the LLM itself to classify it.
    # -----------------------------------------------------------------
    def router_node(state: GraphState) -> GraphState:
        router_prompt = ChatPromptTemplate.from_messages([
            ("system",
             "You are a routing classifier. Decide if the user's question "
             "could plausibly be answered by looking up information in a "
             "set of uploaded documents (e.g. it's a factual or specific "
             "question), or if it's small talk / a greeting / completely "
             "unrelated (e.g. 'hello', 'how are you', 'what's the weather'). "
             "Respond with EXACTLY one word: RETRIEVE or DECLINE. No punctuation."),
            ("user", "{question}"),
        ])
        chain = router_prompt | llm
        result = chain.invoke({"question": state["question"]})
        decision = result.content.strip().upper()

        # Default to RETRIEVE if the model responds with anything unexpected -
        # safer to attempt an answer than to wrongly refuse a real question.
        state["route"] = "retrieve" if "RETRIEVE" in decision else "decline"
        return state

    # -----------------------------------------------------------------
    # NODE 2: RETRIEVE
    # Pulls the most relevant chunks from the vector DB for this question.
    # -----------------------------------------------------------------
    def retrieve_node(state: GraphState) -> GraphState:
        docs = retriever.invoke(state["question"])
        # Join all retrieved chunks into one block of text to feed the LLM.
        state["context"] = "\n\n---\n\n".join(doc.page_content for doc in docs)
        return state

    # -----------------------------------------------------------------
    # NODE 3: ANSWER
    # Generates the final answer using ONLY the retrieved context.
    # This is the "Augmented Generation" half of RAG.
    # -----------------------------------------------------------------
    def answer_node(state: GraphState) -> GraphState:
        answer_prompt = ChatPromptTemplate.from_messages([
            ("system",
             "You are an enterprise knowledge assistant. Answer the user's "
             "question using ONLY the context below. If the answer isn't "
             "in the context, say you don't have that information - do not "
             "make anything up.\n\nContext:\n{context}"),
            ("user", "{question}"),
        ])
        chain = answer_prompt | llm
        result = chain.invoke({
            "context": state["context"],
            "question": state["question"],
        })
        state["answer"] = result.content
        return state

    # -----------------------------------------------------------------
    # NODE 4: DECLINE
    # No LLM call needed - just a fixed, honest response.
    # -----------------------------------------------------------------
    def decline_node(state: GraphState) -> GraphState:
        state["answer"] = (
            "I can only answer questions based on the documents you've "
            "uploaded. Try asking something related to their content."
        )
        return state

    # -----------------------------------------------------------------
    # WIRING: this is the actual "graph" part - defining nodes and the
    # edges (rules) that connect them.
    # -----------------------------------------------------------------
    graph = StateGraph(GraphState)
    graph.add_node("router", router_node)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("generate_answer", answer_node)
    graph.add_node("decline", decline_node)

    graph.add_edge(START, "router")

    # Conditional edge: after "router" runs, look at state["route"] and
    # decide which node runs next. This is the actual decision point.
    graph.add_conditional_edges(
        "router",
        lambda state: state["route"],
        {"retrieve": "retrieve", "decline": "decline"},
    )

    graph.add_edge("retrieve", "generate_answer")
    graph.add_edge("generate_answer", END)
    graph.add_edge("decline", END)

    return graph.compile()
