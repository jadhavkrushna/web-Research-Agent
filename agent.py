"""5-Stage Deep Web Research Agent using LangGraph + DuckDuckGo + Gemini."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import re
from typing import Annotated, TypedDict

from bs4 import BeautifulSoup
from ddgs import DDGS
from dotenv import load_dotenv
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
import requests

load_dotenv(Path(__file__).resolve().parent / ".env")

USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/131.0.0.0 Safari/537.36"


class ResearchState(TypedDict):
    messages: Annotated[list, add_messages]
    question: str
    context: str
    queries: list[str]
    search_results: list[dict]
    extracted_sources: list[dict]
    iteration: int
    needs_more: bool
    report: str


def call_gemini(prompt: str, json_mode: bool = False) -> str:
    api_key = os.getenv("GEMINI_API_KEY")
    model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    if not api_key:
        raise ValueError("GEMINI_API_KEY is not set in .env")

    body: dict = {"contents": [{"parts": [{"text": prompt}]}]}
    if json_mode:
        body["generationConfig"] = {"responseMimeType": "application/json"}

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    resp = requests.post(url, json=body, timeout=60)
    resp.raise_for_status()
    data = resp.json()
    return (
        data.get("candidates", [{}])[0]
        .get("content", {})
        .get("parts", [{}])[0]
        .get("text", "")
        .strip()
    )


def parse_json_safe(text: str, fallback):
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.IGNORECASE)
    try:
        return json.loads(cleaned)
    except Exception:
        return fallback


# 1. Query Planning
def plan_queries(state: ResearchState) -> dict:
    prompt = (
        "You are a search query planner. Generate 3 to 5 clean, standalone web search queries "
        "focused strictly on the user's question below.\n"
        "If the question asks about latest/recent/current/this-year topics, include '2026' in the queries.\n"
        "Return ONLY a JSON array of strings.\n\n"
        f"Question: {state['question']}"
    )
    raw = call_gemini(prompt, json_mode=True)
    queries = parse_json_safe(raw, [state["question"]])
    if not isinstance(queries, list) or not queries:
        queries = [state["question"]]
    return {"queries": [str(q).strip() for q in queries[:5] if str(q).strip()]}


# 2. Parallel Web Research (DuckDuckGo)
def _ddg_search(query: str, max_results: int = 5) -> list[dict]:
    try:
        with DDGS() as ddgs:
            rows = list(ddgs.text(query, max_results=max_results))
        return [
            {
                "title": r.get("title", "Untitled"),
                "url": r.get("href") or r.get("url", ""),
                "snippet": r.get("body") or r.get("snippet", ""),
                "query": query,
            }
            for r in rows
            if r.get("href") or r.get("url")
        ]
    except Exception as exc:
        print(f"[search error] query={query!r}: {exc}")
        return []


def parallel_search(state: ResearchState) -> dict:
    queries = state.get("queries") or [state["question"]]
    existing = list(state.get("search_results") or [])
    seen_urls = {r["url"] for r in existing if r.get("url")}

    with ThreadPoolExecutor(max_workers=min(5, len(queries))) as pool:
        futures = [pool.submit(_ddg_search, q, 5) for q in queries]
        for fut in as_completed(futures):
            for item in fut.result():
                if item["url"] not in seen_urls:
                    seen_urls.add(item["url"])
                    existing.append(item)

    return {"search_results": existing[:20]}


# 2b. Relevance & 2026 Freshness Filtering
def filter_results(state: ResearchState) -> dict:
    results = state.get("search_results") or []
    if not results:
        return {"search_results": []}

    q_lower = state["question"].lower()
    wants_fresh = any(w in q_lower for w in ("latest", "recent", "current", "this year", "2026", "today", "new"))

    filtered = []
    seen_domains = set()
    for r in results:
        text_blob = f"{r.get('title', '')} {r.get('snippet', '')} {r.get('url', '')}"
        if wants_fresh and re.search(r"\b(2019|2020|2021|2022|2023)\b", text_blob) and "2026" not in text_blob and "2025" not in text_blob:
            continue
        domain = re.sub(r"^https?://(?:www\.)?", "", r.get("url", "")).split("/")[0]
        if domain in seen_domains:
            continue
        seen_domains.add(domain)
        filtered.append(r)

    return {"search_results": (filtered or results)[:10]}


# 3. Webpage Extraction
def _fetch_page(item: dict) -> dict:
    url = item.get("url", "")
    text = item.get("snippet", "")
    try:
        resp = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=12)
        if resp.ok and "text/html" in resp.headers.get("content-type", "").lower():
            soup = BeautifulSoup(resp.text, "html.parser")
            for tag in soup(["script", "style", "nav", "footer", "header", "aside", "noscript"]):
                tag.decompose()
            extracted = " ".join(soup.get_text(" ", strip=True).split())
            if len(extracted) > 200:
                text = extracted[:6000]
    except Exception as exc:
        print(f"[extract warn] url={url}: {exc}")
    return {
        "title": item.get("title", "Untitled"),
        "url": url,
        "content": text,
    }


def extract_pages(state: ResearchState) -> dict:
    results = state.get("search_results") or []
    already = {s["url"]: s for s in (state.get("extracted_sources") or []) if s.get("url")}
    to_fetch = [r for r in results if r.get("url") and r["url"] not in already][:12]

    if to_fetch:
        with ThreadPoolExecutor(max_workers=6) as pool:
            for item in pool.map(_fetch_page, to_fetch):
                already[item["url"]] = item

    return {"extracted_sources": list(already.values())[:15]}


# 4. Research Evaluation
def evaluate_research(state: ResearchState) -> dict:
    iteration = state.get("iteration", 0)
    if iteration >= 2 or len(state.get("extracted_sources") or []) >= 12:
        return {"needs_more": False, "iteration": iteration + 1}

    sources_preview = "\n".join(
        f"- {s['title']}: {s['content'][:300]}"
        for s in (state.get("extracted_sources") or [])[:8]
    )
    prompt = (
        "Evaluate if these extracted sources are sufficient to answer the user's question thoroughly.\n"
        "Return ONLY JSON: {\"sufficient\": true/false, \"follow_up_queries\": [\"...\"]}\n\n"
        f"Question: {state['question']}\n\nSources:\n{sources_preview}"
    )
    parsed = parse_json_safe(
        call_gemini(prompt, json_mode=True),
        {"sufficient": False, "follow_up_queries": [f"{state['question']} 2026"]},
    )
    sufficient = bool(parsed.get("sufficient", False))
    follow_ups = [str(q).strip() for q in (parsed.get("follow_up_queries") or [])[:3] if str(q).strip()]

    return {
        "needs_more": (not sufficient) and bool(follow_ups),
        "queries": follow_ups if follow_ups else state.get("queries", []),
        "iteration": iteration + 1,
    }


def route_after_eval(state: ResearchState) -> str:
    return "search" if state.get("needs_more") else "report"


# 5. Report Generation
def generate_report(state: ResearchState) -> dict:
    sources = state.get("extracted_sources") or []
    evidence = "\n\n".join(
        f"[{i + 1}] Title: {s['title']}\nURL: {s['url']}\nContent: {s['content']}"
        for i, s in enumerate(sources)
    )
    prompt = (
        "You are ResearchAI, a rigorous research analyst. Today's date is 2026-12-19.\n"
        "Write a detailed, evidence-backed answer based ONLY on the collected evidence below.\n"
        "Requirements:\n"
        "- Prioritize recent 2025-2026 developments and explicitly state dates/versions when present.\n"
        "- Cite specific facts, figures, and examples with inline numbered citations like [1], [2].\n"
        "- Note any evidence gaps honestly rather than filling them with generic claims.\n\n"
        f"Conversation context:\n{state.get('context', '')}\n\n"
        f"Question: {state['question']}\n\n"
        f"Collected Evidence:\n{evidence}"
    )
    report = call_gemini(prompt) or "No answer generated."
    return {"report": report}


def build_graph():
    graph = StateGraph(ResearchState)
    graph.add_node("plan", plan_queries)
    graph.add_node("search", parallel_search)
    graph.add_node("filter", filter_results)
    graph.add_node("extract", extract_pages)
    graph.add_node("evaluate", evaluate_research)
    graph.add_node("report", generate_report)

    graph.set_entry_point("plan")
    graph.add_edge("plan", "search")
    graph.add_edge("search", "filter")
    graph.add_edge("filter", "extract")
    graph.add_edge("extract", "evaluate")
    graph.add_conditional_edges("evaluate", route_after_eval, {"search": "search", "report": "report"})
    graph.add_edge("report", END)
    return graph.compile()


# --------------------------------------------------
# Chatbot Function for FastAPI
# --------------------------------------------------

def answer_chat(
    message: str,
    history: list[dict] | None = None,
    cancel_event=None
) -> tuple[str, list[dict]]:
    """Run the 5-stage Deep Research pipeline for FastAPI."""
    if cancel_event and cancel_event.is_set():
        raise InterruptedError("Request cancelled.")

    history = history or []
    context = ""
    if history:
        lines = [f"{item.get('role', 'user')}: {item.get('content', '')}" for item in history[-6:]]
        context = "\n".join(lines)

    agent = build_graph()
    result = agent.invoke({
        "question": message.strip(),
        "context": context,
        "messages": [],
        "queries": [],
        "search_results": [],
        "extracted_sources": [],
        "iteration": 0,
        "needs_more": False,
        "report": "",
    })

    if cancel_event and cancel_event.is_set():
        raise InterruptedError("Request cancelled.")

    answer = result.get("report", "No answer generated.")
    sources = result.get("extracted_sources", [])
    return answer, sources


def main():
    parser = argparse.ArgumentParser(description="5-Stage Deep Web Research Agent")
    parser.add_argument("--query", default="latest advances in AI agents 2026", help="Research query")
    args = parser.parse_args()

    print(f"\nResearching: {args.query}\n")
    answer, sources = answer_chat(args.query)
    print("=" * 60)
    print("RESEARCH REPORT")
    print("=" * 60)
    print(answer)
    print(f"\nSources extracted: {len(sources)}")


if __name__ == "__main__":
    main()
