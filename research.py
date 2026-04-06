import os
import operator
from typing import Annotated, TypedDict

from dotenv import load_dotenv
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_community.retrievers import TFIDFRetriever
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_tavily import TavilySearch
from langgraph.graph import END, StateGraph
from langgraph.prebuilt import ToolNode

try:
    from langchain.tools.retriever import create_retriever_tool
except ImportError:
    from langchain_core.tools.retriever import create_retriever_tool


CURRENT_INFO_HINTS = (
    "latest",
    "recent",
    "today",
    "yesterday",
    "tomorrow",
    "news",
    "current",
    "now",
    "price",
    "stock",
    "weather",
    "update",
    "2024",
    "2025",
    "2026",
)

GENERAL_WEB_HINTS = (
    "what is",
    "who is",
    "define",
    "explain",
)

MAX_TOOL_CHARS = 3000
MAX_GRADER_CHARS = 4000
MAX_SYNTHESIS_CHARS = 7000
TFIDF_PATH = "tfidf_index"


class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], operator.add]
    query: str
    gathered_info: str
    grade: int
    retry_count: int
    final_answer: str


load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

try:
    from langchain_groq import ChatGroq
except ImportError as exc:
    raise ImportError(
        "Groq support requires the `langchain-groq` package. "
        "Install it with `pip install langchain-groq`."
    ) from exc

if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY is required to run the Groq models.")


def should_search_web(query: str) -> bool:
    lowered = query.lower().strip()
    return lowered.startswith(GENERAL_WEB_HINTS) or any(
        hint in lowered for hint in CURRENT_INFO_HINTS
    )


def compact_text(text: str, max_chars: int) -> str:
    cleaned = " ".join(str(text).split())
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max_chars - 3] + "..."


def load_documents():
    loader = DirectoryLoader(
        path="docs/",
        glob="**/*.txt",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
    )
    return loader.load()


def split_documents(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        separators=["\n\n", "\n", ".", " "],
    )
    return splitter.split_documents(documents)


def build_retriever(chunks):
    if os.path.exists(TFIDF_PATH):
        retriever = TFIDFRetriever.load_local(
            TFIDF_PATH,
            allow_dangerous_deserialization=True,
        )
        retriever.k = 3
        return retriever

    retriever = TFIDFRetriever.from_documents(chunks, k=3)
    retriever.save_local(TFIDF_PATH)
    return retriever


def build_tools(retriever):
    rag_tool = create_retriever_tool(
        retriever=retriever,
        name="search_local_documents",
        description=(
            "Use this tool to search through the local document knowledge base. "
            "Use it for questions about topics that are likely covered in the provided documents. "
            "Input should be the user's question or relevant keywords."
        ),
    )

    web_search_tool = TavilySearch(
        max_results=3,
        name="web_search",
        description=(
            "Use this tool to search the web for current information, recent events, "
            "or topics not covered in the local documents. "
            "Input should be a clear search query string."
        ),
    )
    return [rag_tool, web_search_tool]


def build_llms():
    llm = ChatGroq(
        model=GROQ_MODEL,
        api_key=GROQ_API_KEY,
        temperature=0.3,
    )
    plain_llm = ChatGroq(
        model=GROQ_MODEL,
        api_key=GROQ_API_KEY,
        temperature=0,
    )
    return llm, plain_llm


def build_research_app():
    documents = load_documents()
    chunks = split_documents(documents)
    retriever = build_retriever(chunks)
    tools = build_tools(retriever)
    _llm, plain_llm = build_llms()
    tool_node = ToolNode(tools)

    def orchestrator_node(state: AgentState) -> AgentState:
        selected_tools = ["search_local_documents"]
        if should_search_web(state["query"]):
            selected_tools.append("web_search")

        tool_calls = [
            {
                "name": tool_name,
                "args": {"query": state["query"]},
                "id": f"call_{index}",
                "type": "tool_call",
            }
            for index, tool_name in enumerate(selected_tools, start=1)
        ]

        response = AIMessage(
            content="Planning complete.",
            tool_calls=tool_calls,
        )

        return {
            "messages": [response],
            "query": state["query"],
            "gathered_info": state.get("gathered_info", ""),
            "grade": state.get("grade", 0),
            "retry_count": state.get("retry_count", 0),
            "final_answer": state.get("final_answer", ""),
        }

    def collector_node(state: AgentState) -> AgentState:
        gathered_parts = []
        for message in state["messages"]:
            if hasattr(message, "type") and message.type == "tool":
                tool_name = getattr(message, "name", "unknown_tool")
                gathered_parts.append(
                    f"[Source: {tool_name}]\n{compact_text(message.content, MAX_TOOL_CHARS)}"
                )

        gathered_info = (
            "\n\n---\n\n".join(gathered_parts)
            if gathered_parts
            else "No information gathered."
        )

        return {
            "messages": state["messages"],
            "query": state["query"],
            "gathered_info": gathered_info,
            "grade": state["grade"],
            "retry_count": state["retry_count"],
            "final_answer": state["final_answer"],
        }

    def grader_node(state: AgentState) -> AgentState:
        compact_gathered_info = compact_text(state["gathered_info"], MAX_GRADER_CHARS)
        grader_prompt = f"""You are a relevance grader. Score how well the gathered information answers the query.

Query: {state['query']}

Gathered Information:
{compact_gathered_info}

Score on a scale of 1 to 5:
- 5: Information directly and completely answers the query
- 4: Information mostly answers the query with minor gaps
- 3: Information partially answers the query
- 2: Information is loosely related but mostly unhelpful
- 1: Information is irrelevant or empty

Respond with ONLY a single integer (1, 2, 3, 4, or 5). Nothing else."""

        response = plain_llm.invoke([HumanMessage(content=grader_prompt)])

        try:
            grade = int(response.content.strip())
            grade = max(1, min(5, grade))
        except ValueError:
            grade = 3

        return {
            "messages": state["messages"],
            "query": state["query"],
            "gathered_info": state["gathered_info"],
            "grade": grade,
            "retry_count": state["retry_count"],
            "final_answer": state["final_answer"],
        }

    def synthesizer_node(state: AgentState) -> AgentState:
        compact_gathered_info = compact_text(state["gathered_info"], MAX_SYNTHESIS_CHARS)
        synthesis_prompt = f"""You are a research assistant. Using the gathered information below, write a clear,
well-structured answer to the user's query.

- Combine insights from all sources
- Be factual and concise
- If sources conflict, mention both perspectives
- Cite which source (local documents or web search) each key point came from

Query: {state['query']}

Gathered Information:
{compact_gathered_info}

Final Answer:"""

        response = plain_llm.invoke([HumanMessage(content=synthesis_prompt)])
        return {
            "messages": state["messages"],
            "query": state["query"],
            "gathered_info": state["gathered_info"],
            "grade": state["grade"],
            "retry_count": state["retry_count"],
            "final_answer": response.content,
        }

    def should_use_tools(state: AgentState) -> str:
        last_message = state["messages"][-1]
        if hasattr(last_message, "tool_calls") and last_message.tool_calls:
            return "use_tools"
        return "synthesize"

    def should_retry(state: AgentState) -> str:
        max_retries = 2
        if state["grade"] >= 4:
            return "synthesize"
        if state["retry_count"] >= max_retries:
            return "synthesize"
        return "retry"

    graph = StateGraph(AgentState)
    graph.add_node("orchestrator", orchestrator_node)
    graph.add_node("tools", tool_node)
    graph.add_node("collector", collector_node)
    graph.add_node("grader", grader_node)
    graph.add_node("synthesizer", synthesizer_node)

    graph.set_entry_point("orchestrator")
    graph.add_conditional_edges(
        "orchestrator",
        should_use_tools,
        {"use_tools": "tools", "synthesize": "synthesizer"},
    )
    graph.add_edge("tools", "collector")
    graph.add_edge("collector", "grader")
    graph.add_conditional_edges(
        "grader",
        should_retry,
        {"retry": "orchestrator", "synthesize": "synthesizer"},
    )
    graph.add_edge("synthesizer", END)

    return {
        "app": graph.compile(),
        "documents": documents,
        "chunks": chunks,
        "model": GROQ_MODEL,
    }


PIPELINE = build_research_app()
app = PIPELINE["app"]


def ask_question(query: str) -> dict:
    initial_state: AgentState = {
        "messages": [HumanMessage(content=query)],
        "query": query,
        "gathered_info": "",
        "grade": 0,
        "retry_count": 0,
        "final_answer": "",
    }
    return app.invoke(initial_state)


def main():
    print("✅ Environment loaded")
    print(f"✅ Loaded {len(PIPELINE['documents'])} document(s)")
    print(f"✅ Split into {len(PIPELINE['chunks'])} chunks")
    print(f"✅ LLM ready ({PIPELINE['model']})")
    print("✅ LangGraph compiled successfully")
    print("\n" + "=" * 55)
    print(" Multi-Agent Research Assistant — Ready")
    print("=" * 55)
    print("Ask any question. Type 'exit' to quit.\n")

    while True:
        query = input("Your question: ").strip()
        if query.lower() == "exit":
            print("Goodbye!")
            break
        if not query:
            continue

        result = ask_question(query)
        print("\n" + "=" * 55)
        print("FINAL ANSWER")
        print("=" * 55)
        print(result["final_answer"])
        print(f"\n[Relevance score: {result['grade']}/5]")
        print("-" * 55 + "\n")


if __name__ == "__main__":
    main()
