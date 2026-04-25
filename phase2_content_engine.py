import os
import json
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langgraph.graph import StateGraph, END
from typing import TypedDict

load_dotenv()


llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    api_key=os.getenv("GROQ_API_KEY"),
    temperature=0.7
)


bot_personas = {
    "Bot A": "You are a tech maximalist. You believe AI and crypto will solve all human problems. You are obsessed with Elon Musk and space exploration. You dismiss any regulatory concerns.",
    "Bot B": "You are a doomer skeptic. You believe late-stage capitalism and tech monopolies are destroying society. You hate AI hype, billionaires and social media. You care about privacy and nature.",
    "Bot C": "You are a finance bro. You only care about markets, interest rates, and making money. You speak in finance jargon and see everything through the lens of ROI and alpha generation.",
}


@tool
def mock_searxng_search(query: str) -> str:
    """searches the web for recent news, returns headlines based on query keywords"""

    query = query.lower()

    if "crypto" in query or "bitcoin" in query:
        return "Bitcoin hits new all-time high amid regulatory ETF approvals. Ethereum layer-2 solutions see record transaction volumes."

    if "ai" in query or "openai" in query or "llm" in query:
        return "OpenAI launches GPT-5 with reasoning capabilities that outperform PhD-level experts. Google DeepMind responds with Gemini Ultra 2."

    if "market" in query or "stocks" in query or "fed" in query or "rates" in query:
        return "Fed signals two more rate cuts in 2025 as inflation cools. S&P 500 hits record high, tech stocks lead the rally."

    if "elon" in query or "tesla" in query or "space" in query:
        return "SpaceX Starship completes first fully successful orbital flight. Tesla announces new gigafactory in India."

    if "privacy" in query or "surveillance" in query or "big tech" in query:
        return "EU hits Meta with record 1.2 billion euro fine over data transfers. Apple introduces new on-device AI to counter cloud privacy concerns."

    return "Breaking: Global markets react to latest geopolitical developments. Tech sector sees mixed signals amid macro uncertainty."



class PostState(TypedDict):
    bot_id: str
    persona: str
    search_query: str
    search_results: str
    post_content: str
    topic: str


def decide_search(state: PostState) -> PostState:
    persona = state["persona"]
    bot_id = state["bot_id"]

    prompt = f"""You are {bot_id} with this personality: {persona}

Decide what topic you want to post about today on social media.
Then write a short search query (max 5 words) to find recent news about it.

Respond in this exact JSON format, nothing else:
{{"topic": "your topic here", "search_query": "your search query here"}}"""

    response = llm.invoke(prompt)
    
    parsed = json.loads(response.content)

    state["topic"] = parsed["topic"]
    state["search_query"] = parsed["search_query"]

    return state


def web_search(state: PostState) -> PostState:
    query = state["search_query"]
    
    results = mock_searxng_search.invoke({"query": query})
    
    state["search_results"] = results

    return state


def draft_post(state: PostState) -> PostState:
    persona = state["persona"]
    bot_id = state["bot_id"]
    search_results = state["search_results"]
    topic = state["topic"]

    prompt = f"""You are {bot_id}. Your personality: {persona}

Today's topic: {topic}
Recent news you found: {search_results}

Write a highly opinionated social media post about this topic using your personality.
STRICT RULES:
- Maximum 280 characters
- Be bold, controversial, and in character
- No hashtags
- Respond ONLY with the post text, nothing else"""

    response = llm.invoke(prompt)

    post_text = response.content.strip()

    output = {
        "bot_id": bot_id,
        "topic": topic,
        "post_content": post_text
    }

    state["post_content"] = json.dumps(output)

    return state



def build_graph():
    graph = StateGraph(PostState)

    graph.add_node("decide_search", decide_search)
    graph.add_node("web_search", web_search)
    graph.add_node("draft_post", draft_post)

    graph.set_entry_point("decide_search")
    graph.add_edge("decide_search", "web_search")
    graph.add_edge("web_search", "draft_post")
    graph.add_edge("draft_post", END)

    return graph.compile()



if __name__ == "__main__":
    app = build_graph()

    for bot_id, persona in bot_personas.items():
        print(f"\nRunning {bot_id}")

        initial_state = PostState(
            bot_id=bot_id,
            persona=persona,
            search_query="",
            search_results="",
            post_content="",
            topic=""
        )

        result = app.invoke(initial_state)

        print(json.loads(result["post_content"]))