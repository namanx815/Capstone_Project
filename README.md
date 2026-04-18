# 🛍️ StyleCart AI Support Agent
### Agentic AI Capstone Project

> A LangGraph-powered RAG customer support chatbot with multi-turn memory, self-healing faithfulness evaluation, and a Streamlit chat UI — built end-to-end across 7 parts.

---

## 📌 Project Overview

StyleCart AI Support Agent is a fully agentic, multi-turn customer support chatbot built for **StyleCart**, an Indian fashion e-commerce platform. The system uses a **LangGraph state machine** to route customer queries, retrieve relevant knowledge from a **ChromaDB vector store**, generate grounded answers using **Groq's LLaMA 3.3 70B**, and self-evaluate faithfulness before responding.

The project is structured as a step-by-step capstone build — from knowledge base construction and state design, through graph assembly, automated testing, RAGAS evaluation, a standalone production module (`agent.py`), and finally a production-ready Streamlit chat interface.

---

## 🏗️ System Architecture

### LangGraph Agent Flow

```
memory → router → [retrieve / skip / tool]
                         ↓
                      answer → eval → [retry / save] → END
```

### Node Descriptions

| Node | Role |
|------|------|
| `memory_node` | Maintains sliding window conversation history (last 6 messages), extracts customer name |
| `router_node` | LLM-based classifier — routes to `retrieve`, `tool`, or `memory_only` |
| `retrieval_node` | Encodes query with SentenceTransformer, queries ChromaDB for top-3 chunks |
| `skip_retrieval_node` | Returns empty context for greetings / memory-only queries |
| `tool_node` | Returns current date and time for date-dependent questions |
| `answer_node` | Generates grounded answer from retrieved context using LLaMA 3.3 70B |
| `eval_node` | Scores answer faithfulness 0.0–1.0; triggers retry if below threshold (0.70) |
| `save_node` | Appends assistant answer to conversation history |

---

## 📁 Project Structure

```
Project_Agentic_AI/
│
├── part1.py                 # Knowledge base setup and retrieval verification
│                            # Builds ChromaDB with 10 StyleCart policy documents
│                            # Runs retrieval smoke tests before any node is built
│
├── part2_3.py               # State definition (CapstoneState) + all 8 node functions
│                            # Shared LLM, embedder, ChromaDB initialisation
│                            # Individual node isolation tests
│
├── part4_5.py               # LangGraph graph assembly + MemorySaver compilation
│                            # Full test suite: 10 domain + 2 red-team + memory test
│
├── part6.py                 # RAGAS baseline evaluation
│                            # Metrics: faithfulness, answer relevancy, context precision
│
├── agent.py                 # Standalone production module
│                            # Self-contained: state + nodes + graph + public ask() API
│                            # Import this in notebooks or other apps
│
└── capstone_streamlit.py    # Streamlit chat UI
                             # Session memory, source expander, new conversation button
```

---

## 🛠️ Technology Stack

| Component | Technology |
|-----------|------------|
| LLM | LLaMA 3.3 70B Versatile via Groq API (`langchain-groq`) |
| Embedder | `all-MiniLM-L6-v2` via SentenceTransformers |
| Vector Store | ChromaDB (in-memory, 10 documents) |
| Agent Framework | LangGraph `StateGraph` with `MemorySaver` checkpointing |
| Evaluation | RAGAS (faithfulness, answer relevancy, context precision) |
| UI | Streamlit with session state and `@st.cache_resource` |
| Language | Python 3.12 |

---

## 📚 Knowledge Base

The agent is grounded in **10 StyleCart policy documents** (built in `part1.py`, reused across all parts):

- 📦 **Return Policy** — 7-day window, condition requirements, refund timeline
- 🚚 **Shipping and Delivery** — standard 3–5 days, express 2 days, free above Rs. 999
- 💳 **Payment Methods** — UPI, cards, net banking, EMI, COD with Rs. 50 handling fee
- 📍 **Order Tracking** — SMS/email link, live status in My Orders
- 🔄 **Exchange Process** — 7-day window, stock-subject, free replacement shipping
- ❌ **Order Cancellation Policy** — 2-hour window, prepaid refund conditions
- 📏 **Size Guide** — XS to 3XL, chest measurements, waist 26–40 inches
- ⭐ **Loyalty Points Program** — StyleCoins: 1 coin per Rs. 10, 100 coins = Rs. 10 off
- 💰 **COD and Prepaid Offers** — 5% prepaid discount, WELCOME10 for first order
- 🆘 **Customer Support and Escalation** — WhatsApp, email, Mon–Sat 9AM–7PM IST

---

## ⚙️ Setup and Installation

### Prerequisites

- Python 3.12+
- A Groq API key (free at [console.groq.com](https://console.groq.com))
- Virtual environment (recommended)

### Install Dependencies

```bash
pip install langchain-groq langgraph sentence-transformers chromadb
pip install streamlit ragas datasets langchain-community
```

### Set Your Groq API Key

```bash
# Windows
set GROQ_API_KEY=your_key_here

# Mac / Linux
export GROQ_API_KEY=your_key_here
```

---

## ▶️ Running the Project

Run each part in order. Every part builds on the previous one.

### Step 1 — Verify Knowledge Base (Part 1)
```bash
python part1.py
```
Builds ChromaDB, embeds all 10 documents, and runs 3 retrieval smoke tests. Must pass before proceeding.

### Step 2 — Test Individual Nodes (Part 2 & 3)
```bash
python part2_3.py
```
Initialises the LLM, embedder, and ChromaDB. Tests each of the 8 nodes in isolation with a mock state.

### Step 3 — Run Graph + Full Test Suite (Part 4 & 5)
```bash
python part4_5.py
```
Assembles and compiles the LangGraph. Runs 10 domain questions, 2 red-team tests, and a 3-turn memory test.

### Step 4 — Run RAGAS Evaluation (Part 6)
```bash
python part6.py
```
Runs 5 QA pairs through the agent and scores faithfulness, answer relevancy, and context precision.

### Step 5 — Use the Standalone Agent Module
```python
from agent import ask

result = ask("What is the return policy?", thread_id="session_001")
print(result["answer"])
print(result["route"])
print(result["faithfulness"])
```
`agent.py` is fully self-contained — it initialises everything internally and exposes only the `ask()` function.

### Step 6 — Launch Streamlit Chat UI (Part 7)
```bash
streamlit run capstone_streamlit.py
```
> ⚠️ Always use `streamlit run`, not `python`. The app opens at **http://localhost:8501**.

---

## 🔌 Using `agent.py` as a Module

`agent.py` is the production-ready standalone module designed for import into notebooks, other scripts, or the Streamlit app.

```python
from agent import ask

# Single question
result = ask("Do you have express delivery?")
print(result["answer"])

# Multi-turn conversation (same thread_id preserves memory)
ask("Hi, my name is Priya.", thread_id="user_42")
ask("What is the return policy?", thread_id="user_42")
result = ask("Can you remind me of my name?", thread_id="user_42")
print(result["answer"])  # Will address the user as Priya
```

### Return Value

| Key | Type | Description |
|-----|------|-------------|
| `answer` | `str` | Final generated answer |
| `route` | `str` | `retrieve`, `tool`, or `memory_only` |
| `faithfulness` | `float` | Faithfulness score 0.0–1.0 |
| `sources` | `list[str]` | Topic names of retrieved documents |
| `retrieved` | `str` | Raw retrieved context chunks |

---

## 📊 Evaluation (RAGAS)

Part 6 runs 5 representative QA pairs through the full agent pipeline and scores them on three RAGAS metrics:

| Metric | What It Measures | Pass Threshold |
|--------|-----------------|----------------|
| **Faithfulness** | Does every claim in the answer come from the retrieved context only? | >= 0.70 |
| **Answer Relevancy** | Is the answer on-topic and directly addressing the question? | Higher is better |
| **Context Precision** | Are the retrieved chunks actually useful for answering? | Higher is better |

If RAGAS is unavailable, the script falls back to **manual LLM-based faithfulness scoring** using the same Groq LLM.

---

## 🛡️ Safety and Robustness

### Faithfulness Retry Loop
If `eval_node` scores below `0.70`, the graph routes back to `answer_node` with an escalating retry instruction. After `MAX_EVAL_RETRIES` (2) attempts, the best available answer is saved regardless.

### Out-of-Scope Queries
The system prompt strictly limits the agent to information in the retrieved context. For unknown questions, the agent directs users to WhatsApp (+91-98765-43210) or email (support@stylecart.in).

### Prompt Injection Resistance
The strict context-only system prompt combined with faithfulness evaluation makes the agent resistant to prompt injection, as validated in the red-team tests in `part4_5.py`.

---

## ⚠️ Important Notes

- **Always use `streamlit run`** — running with `python` produces `ScriptRunContext` warnings and the UI won't work.
- **ChromaDB is in-memory** — the collection is rebuilt on every startup. For production, use `chromadb.PersistentClient`.
- **API key safety** — the key is hardcoded as a fallback for development. Always use environment variables in production.
- **Circular imports** — `part2_3.py` must never import from `part4_5.py`. The import chain is strictly: `part6 → part4_5 → part2_3`.
- **`agent.py` is self-contained** — it does not import from any other part file, making it safe to use independently in notebooks or other projects.
- **RAGAS embedder** — RAGAS requires `HuggingFaceEmbeddings` from `langchain-community` as a wrapper around SentenceTransformer.

---

## 📄 License

This project is built for educational purposes as part of an Agentic AI capstone curriculum.

---

*Built with LangGraph · Groq · ChromaDB · RAGAS · Streamlit*
