"""Web Research Agent using LangGraph + Tavily Search + Gemini."""

import argparse
import os
from typing import Annotated, TypedDict

import requests
from dotenv import load_dotenv
from langchain_tavily import TavilySearch
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages

load_dotenv()


class ResearchState(TypedDict):
    messages: Annotated[list, add_messages]
    query: str
    search_results: list[dict]
    report: str


def search_web(state: ResearchState) -> ResearchState:
    tool = TavilySearch(max_results=5)
    raw_results = tool.invoke(state["query"])
    if isinstance(raw_results, dict):
        results = raw_results.get("results", [])
    elif isinstance(raw_results, list):
        results = raw_results
    else:
        results = []
    return {"search_results": results}


def synthesize_report(state: ResearchState) -> ResearchState:
    api_key = os.getenv("GEMINI_API_KEY")
    model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    if not api_key:
        raise ValueError("GEMINI_API_KEY is not set in .env")

    results_text = "\n\n".join(
        f"Source: {r.get('url', 'N/A')}\nTitle: {r.get('title', 'N/A')}\nContent: {r.get('content', '')[:500]}"
        for r in state["search_results"]
    )

    prompt = (
        "You are a research analyst. Synthesize the search results into a clear, "
        "structured report with: Summary, Key Findings (bullet points), and Sources.\n\n"
        f"Research query: {state['query']}\n\nSearch results:\n{results_text}"
    )

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    resp = requests.post(
        url,
        json={"contents": [{"parts": [{"text": prompt}]}]},
        timeout=60,
    )
    resp.raise_for_status()
    data = resp.json()
    report = (
        data.get("candidates", [{}])[0]
        .get("content", {})
        .get("parts", [{}])[0]
        .get("text", "No answer generated.")
    )
    return {"report": report}


def build_graph():
    graph = StateGraph(ResearchState)
    graph.add_node("search", search_web)
    graph.add_node("synthesize", synthesize_report)
    graph.set_entry_point("search")
    graph.add_edge("search", "synthesize")
    graph.add_edge("synthesize", END)
    return graph.compile()


# --------------------------------------------------
# Chatbot Function for FastAPI
# --------------------------------------------------

def answer_chat(
    message: str,
    history: list[dict] | None = None,
    cancel_event=None
) -> tuple[str, list[dict]]:
    """
    Generate a conversational research answer using
    Tavily + Gemini + LangGraph.
    """
    if cancel_event and cancel_event.is_set():
        raise InterruptedError("Request cancelled.")

    history = history or []

    # Include recent conversation context in the query
    context = ""
    if history:
        context = "\nPrevious conversation:\n"
        for item in history[-6:]:
            role = item.get("role", "user")
            content = item.get("content", "")
            context += f"{role}: {content}\n"

    research_query = f"""
{context}

Current user question:
{message}

Answer the current question using relevant web research.
"""

    agent = build_graph()
    result = agent.invoke({
        "query": research_query,
        "messages": [],
        "search_results": [],
        "report": ""
    })

    if cancel_event and cancel_event.is_set():
        raise InterruptedError("Request cancelled.")

    answer = result.get("report", "No answer generated.")
    sources = [
        {
            "title": item.get("title", "Untitled"),
            "url": item.get("url", ""),
            "content": item.get("content", "")
        }
        for item in result.get("search_results", [])
    ]
    return answer, sources


def main():
    parser = argparse.ArgumentParser(description="Web Research Agent")
    parser.add_argument("--query", default="latest advances in AI agents 2026", help="Research query")
    args = parser.parse_args()

    print(f"\nResearching: {args.query}\n")
    agent = build_graph()
    result = agent.invoke({"query": args.query, "messages": [], "search_results": [], "report": ""})
    print("=" * 60)
    print("RESEARCH REPORT")
    print("=" * 60)
    print(result["report"])


if __name__ == "__main__":
    main()
