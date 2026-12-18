"""Web Research Agent using LangGraph, DuckDuckGo, and Gemini.

Searches the web for a given topic, synthesizes findings, and returns
a structured research report.

Usage:
    python agent.py
    python agent.py --query "latest advances in quantum computing"
"""

import argparse
import re
import os
import time
from datetime import date
from typing import Annotated, TypedDict
from urllib.parse import urlparse

from ddgs import DDGS
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_tavily import TavilySearch
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages

load_dotenv()


class ResearchState(TypedDict):
    messages: Annotated[list, add_messages]
    query: str
    search_results: list[dict]
    report: str
    search_error: str


def search_web(state: ResearchState) -> ResearchState:
    """Try Tavily first, then independent DDGS backends as fallbacks."""
    query = state["query"]
    providers = ["tavily", "bing", "duckduckgo", "brave"]

    for provider in providers:
        if provider == "tavily" and not os.getenv("TAVILY_API_KEY"):
            print("Tavily skipped: TAVILY_API_KEY is not configured.")
            continue
        try:
            print(f"\nSearching using {provider}...")
            if provider == "tavily":
                response = TavilySearch(max_results=5).invoke(query)
                if isinstance(response, dict):
                    raw_results = response.get("results", [])
                elif isinstance(response, list):
                    raw_results = response
                else:
                    raw_results = []
            else:
                with DDGS(timeout=20) as ddgs:
                    raw_results = list(
                        ddgs.text(query, max_results=5, backend=provider)
                    )

            results = []
            seen_urls = set()
            for item in raw_results:
                url = (item.get("url") or item.get("href") or "").strip()
                parsed = urlparse(url)
                if (
                    parsed.scheme not in {"http", "https"}
                    or not parsed.netloc
                    or url in seen_urls
                ):
                    continue
                seen_urls.add(url)
                results.append(
                    {
                        "title": (item.get("title") or "Untitled source").strip(),
                        "url": url,
                        "content": (
                            item.get("content") or item.get("body") or ""
                        ).strip(),
                        "publisher": parsed.netloc.removeprefix("www."),
                    }
                )

            if not results:
                print(f"No usable results from {provider}.")
                continue

            print(
                f"Successfully retrieved {len(results)} results using {provider}."
            )
            return {"search_results": results, "search_error": ""}
        except Exception as exc:
            print(f"{provider} failed: {exc}")
            print("Trying the next provider...")
            time.sleep(1)

    print("\nAll search providers failed.")
    return {
        "search_results": [],
        "search_error": "All search providers failed.",
    }


def synthesize_report(state: ResearchState) -> ResearchState:
    results = state["search_results"]
    if not results:
        reason = state.get("search_error") or "The search returned no usable results."
        body = (
            "## 1. Executive Summary\n\n"
            f"A report on **{state['query']}** could not be prepared because {reason}\n\n"
            "## 2. Introduction\n\n"
            "No retrieved evidence was available for this query.\n\n"
            "## 8. Conclusion\n\n"
            "Retry the query when web search is available to generate an evidence-based report."
        )
        report = format_report(state["query"], body, results)
        return {"report": report, "messages": []}

    llm = ChatGoogleGenerativeAI(
        model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
        google_api_key=os.getenv("GEMINI_API_KEY"),
        temperature=0,
    )

    results_text = "\n\n".join(
        f"[{index}] {result.get('title', 'N/A')}\n"
        f"Content: {result.get('content', '')[:1000]}"
        for index, result in enumerate(results, start=1)
    )

    messages = [
        SystemMessage(
            content=(
                "Write a professional, publication-quality Markdown research "
                "report using only the supplied search content. Use these "
                "numbered sections: 1. Executive Summary; 2. Introduction; "
                "3. Key Findings and Developments (with descriptive 3.1, 3.2, "
                "etc. subsections); 4. Detailed Analysis; 5. Opportunities "
                "and Applications; 6. Challenges and Risks; 7. Future Outlook; "
                "8. Conclusion. Adapt topical subsections to the query, avoid "
                "unsupported details, and clearly label predictions. Use concise "
                "paragraphs, bullets, bold terms, and Markdown tables only when "
                "a comparison is useful. Cite claims with supplied markers like "
                "[1]. Never invent citations, URLs, statistics, titles, or facts. "
                "Do not add the report title, metadata, or a References section; "
                "Python adds those from trusted query and search data. If a "
                "topic area is not covered by the results, say so briefly."
            )
        ),
        HumanMessage(
            content=(
                f"Research Query: {state['query']}\n"
                f"Search Results:\n{results_text}"
            )
        ),
    ]

    try:
        response = llm.invoke(messages)
        report_body = response.content
        if not isinstance(report_body, str):
            report_body = str(report_body)
    except Exception as exc:
        response = None
        report_body = (
            "## 1. Executive Summary\n\n"
            "Report synthesis could not be completed because the Gemini request failed.\n\n"
            "## 2. Introduction\n\n"
            f"The research topic is **{state['query']}**. Search references are listed below.\n\n"
            "## 8. Conclusion\n\n"
            f"Retry report generation after resolving the Gemini error: {exc}"
        )

    valid_citations = {str(index) for index in range(1, len(results) + 1)}
    report_body = re.sub(
        r"\[([^\]]+)\]\(https?://[^)]+\)", r"\1", report_body
    )
    report_body = re.sub(r"https?://\S+", "", report_body)
    report_body = re.sub(
        r"\[(\d+)\]",
        lambda match: match.group(0) if match.group(1) in valid_citations else "",
        report_body,
    )
    report = format_report(state["query"], report_body, results)
    return {"report": report, "messages": [response] if response else []}


def answer_chat(query: str, history: list[dict], cancel_event=None) -> tuple[str, list[dict]]:
    """Research a chat turn and answer it using conversation context."""
    query = query.strip()
    context = "\n".join(
        f"{item['role'].capitalize()}: {item['content']}"
        for item in history[-10:]
        if item.get("role") in {"user", "assistant"} and item.get("content")
    )

    # Add the most recent user topic to brief follow-ups before searching, so
    # questions such as "what about its costs?" are searchable on their own.
    search_query = query
    if history and len(query.split()) <= 8:
        last_user = next(
            (
                item["content"]
                for item in reversed(history)
                if item.get("role") == "user" and item.get("content")
            ),
            "",
        )
        if last_user:
            search_query = f"{last_user}\nFollow-up: {query}"

    search_state = search_web({"query": search_query})
    if cancel_event and cancel_event.is_set():
        raise InterruptedError("Response generation was stopped.")
    results = search_state.get("search_results", [])
    results_text = "\n\n".join(
        f"[{index}] {item['title']}\nURL: {item['url']}\n"
        f"Content: {item['content'][:1800]}"
        for index, item in enumerate(results, start=1)
    ) or "No web sources could be retrieved. Be transparent about this limitation."

    if not os.getenv("GEMINI_API_KEY"):
        raise RuntimeError("GEMINI_API_KEY is not configured on the server.")

    llm = ChatGoogleGenerativeAI(
        model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
        google_api_key=os.getenv("GEMINI_API_KEY"),
        temperature=0.2,
    )
    messages = [
        SystemMessage(
            content=(
                "You are ResearchAI, a helpful conversational web research assistant. "
                "Answer the current question directly, then explain important details "
                "with headings or concise bullets when useful. Use the conversation "
                "history to resolve follow-ups. Ground current claims in the supplied "
                "search results and cite them with their numeric markers, such as [1]. "
                "Do not invent citations, titles, or URLs. If sources are unavailable "
                "or do not support an answer, say so clearly and distinguish general "
                "knowledge from verified current information. Do not output a report "
                "metadata header or a duplicate references list."
            )
        ),
        HumanMessage(
            content=(
                f"Conversation so far:\n{context or '(new conversation)'}\n\n"
                f"Current question: {query}\n\n"
                f"Retrieved web sources:\n{results_text}"
            )
        ),
    ]
    response = llm.invoke(messages)
    if cancel_event and cancel_event.is_set():
        raise InterruptedError("Response generation was stopped.")
    answer = response.content
    if not isinstance(answer, str):
        answer = str(answer)
    valid_citations = {str(index) for index in range(1, len(results) + 1)}
    answer = re.sub(
        r"\[(\d+)\]",
        lambda match: match.group(0) if match.group(1) in valid_citations else "",
        answer,
    )
    answer = re.sub(r"\[([^\]]+)\]\(https?://[^)]+\)", r"\1", answer)
    answer = re.sub(r"https?://\S+", "", answer)
    return answer.strip(), results


def format_report(query: str, body: str, results: list[dict]) -> str:
    """Add trusted report metadata and references around Gemini's report body."""
    generated_date = date.today().isoformat()
    references = ["## 9. References"]
    if results:
        for index, result in enumerate(results, start=1):
            references.extend(
                [
                    f"{index}. **{result['title']}** ({result['publisher']}).",
                    f"   URL: {result['url']}",
                    f"   Accessed: {generated_date}",
                ]
            )
    else:
        references.append("No usable source URLs were retrieved.")

    header = (
        f"# Research Report: {query.strip()}\n\n"
        f"**Generated Date:** {generated_date}  \n"
        f"**Research Topic:** {query.strip()}  \n"
        f"**Sources Retrieved:** {len(results)}"
    )
    return f"{header}\n\n{body.strip()}\n\n" + "\n".join(references) + "\n"


def markdown_to_text(markdown: str) -> str:
    """Convert report Markdown to readable plain text without losing URLs."""
    text = re.sub(r"\[([^\]]+)\]\((https?://[^)]+)\)", r"\1 (\2)", markdown)
    text = re.sub(r"^#{1,6}\s*", "", text, flags=re.MULTILINE)
    text = re.sub(r"\*\*(.*?)\*\*", r"\1", text)
    text = re.sub(r"(?<!\*)\*([^*]+)\*", r"\1", text)
    text = re.sub(r"^\s*[-*]\s+", "- ", text, flags=re.MULTILINE)
    return text


def save_report(report: str) -> None:
    """Write consistent Markdown and plain-text report files."""
    with open("research_report.md", "w", encoding="utf-8", newline="\n") as file:
        file.write(report)
    with open("research_report.txt", "w", encoding="utf-8", newline="\n") as file:
        file.write(markdown_to_text(report))


def build_graph():
    graph = StateGraph(ResearchState)
    graph.add_node("search", search_web)
    graph.add_node("synthesize", synthesize_report)
    graph.set_entry_point("search")
    graph.add_edge("search", "synthesize")
    graph.add_edge("synthesize", END)
    return graph.compile()


def main():
    parser = argparse.ArgumentParser(description="Web Research Agent")
    parser.add_argument(
        "--query",
        default="latest advances in AI agents 2026",
        help="Research query",
    )
    args = parser.parse_args()

    print(f"\nResearching: {args.query}\n")

    agent = build_graph()
    result = agent.invoke(
        {
            "query": args.query,
            "messages": [],
            "search_results": [],
            "report": "",
            "search_error": "",
        }
    )

    print("=" * 60)
    print("RESEARCH REPORT")
    print("=" * 60)
    print(result["report"])
    save_report(result["report"])
    print("\nSaved report to research_report.md and research_report.txt")


if __name__ == "__main__":
    main()
