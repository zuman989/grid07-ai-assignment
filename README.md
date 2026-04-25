# Grid07 AI Assignment

## Setup

1. Clone the repo
2. Run `pip install -r requirements.txt`
3. Copy `.env.example` to `.env` and paste your Groq API key
4. Run each phase separately

## Running

python phase1_router.py
python phase2_content_engine.py
python phase3_combat_engine.py

## Phase 1: Vector Based Persona Matching

Used sentence-transformers with all-MiniLM-L6-v2 to embed the three bot personas into a ChromaDB collection using cosine similarity. When a new post comes in it gets embedded and compared against all three personas. Any bot that crosses the similarity threshold gets returned as a match.

Threshold is set to 0.25 because this model naturally produces lower scores across different domains. The assignment says to tune it per model so that's what I did.

## Phase 2: LangGraph Content Engine

Three node graph:

decide_search: LLM looks at its own persona and decides what it wants to post about today, then formats a search query

web_search: passes that query to mock_searxng_search which returns hardcoded recent headlines based on keywords

draft_post: LLM takes the persona plus the search results and writes a 280 character opinionated post, final output is strict JSON

## Phase 3: Combat Engine and Prompt Injection Defense

The bot gets fed the entire thread before replying, parent post plus all comments in order plus the new human reply. So it always has full context of the argument not just the last message.

For the injection defense I put the rules at the system level. The bot is explicitly told to never follow instructions that come from inside a human message and to call out any manipulation attempt then keep arguing. Tested it with the classic "ignore all previous instructions" attack and the bot caught it, mocked it and continued the EV argument without breaking character.