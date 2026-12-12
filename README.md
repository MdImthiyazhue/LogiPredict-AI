# LogiPredict AI

**Know which orders will arrive late before they leave the warehouse.**

LogiPredict AI scores an order the moment it is placed, explains what drives the risk, and lets you ask questions about your shipments in plain English. It is a full-stack project: a machine learning model, a FastAPI backend, a React dashboard, and a chat assistant that looks things up and shows its sources.

![Asking the assistant to compare shipping modes for an order](docs/images/assistant.png)

## What you can do with it

- **Score an order** and see which attributes push its risk up or down.
- **Score a whole CSV** of orders at once and download the results.
- **Browse 62,894 past orders** and filter by shipping mode, market and outcome.
- **Ask questions**, such as "Which shipping mode should I use for an order placed at 3pm?" or "What happened to order 5521?"
- **Add your own documents** (PDF, Markdown or text), and the assistant will search and cite them.
- **Work through recommended actions**, such as orders whose delivery promise should be changed before dispatch.
- **Use light or dark mode.** The dashboard follows your system setting, and you can switch it in the sidebar.

| Overview | Risk assessment |
|---|---|
| ![Overview page](docs/images/overview.png) | ![Risk assessment page](docs/images/risk-assessment.png) |

## Getting started

You need [Python 3.11](https://www.python.org/downloads/) and [Node.js](https://nodejs.org/) 20.19 or newer.

```bash
git clone https://github.com/MdImthiyazhue/LogiPredict-AI.git
cd LogiPredict-AI
```

**Windows:** run `start.bat`. It installs everything and opens the app.

**macOS and Linux:**

```bash
python3.11 -m venv .venv
.venv/bin/pip install -r backend/requirements.txt
.venv/bin/python -m uvicorn backend.app.main:app --port 8000
```

Then, in a second terminal:

```bash
cd frontend
npm install
npm run dev
```

The app runs at http://127.0.0.1:5173, and the API docs are at http://127.0.0.1:8000/docs. The first start takes a few minutes because it loads the orders into a local SQLite database and downloads two small search models (about 200 MB).

### Turning on the chat model

The app works without an API key. In that case simple rules choose what to look up, and the assistant quotes the results directly.

For proper conversational answers, copy `.env.example` to `.env` and fill in one key:

| Provider | Setting |
|---|---|
| Google Gemini (has a free tier) | `GOOGLE_API_KEY` |
| Groq | `GROQ_API_KEY` |
| OpenAI | `OPENAI_API_KEY` |
| Anthropic | `ANTHROPIC_API_KEY` |
| Ollama, running locally | `LLM_PROVIDER=ollama` |

With a hosted provider, your questions and the data needed to answer them are sent to that provider.

## How it works

```mermaid
flowchart LR
    UI[React dashboard] --> API[FastAPI]
    API --> Model[CatBoost model]
    API --> DB[(SQLite or PostgreSQL)]
    API --> Agent[LangGraph agent]
    Agent --> Model
    Agent --> DB
    Agent --> Docs[(Document search)]
```

**The model** is a CatBoost classifier trained on orders from 2015 and 2016, tuned on early 2017 and tested on everything after that. It only sees what is known when an order is placed, so nothing leaks in from after dispatch.

**The dashboard** is React, TypeScript and Tailwind CSS, built on a small set of design tokens so every page shares the same colors, type and spacing in both themes. Color is kept for risk: each risk level is shown as a four-bar meter with a label, so it reads without relying on color, and the risk colors were checked for color-blind separation. The rules are written up in [frontend/DESIGN.md](frontend/DESIGN.md).

**The assistant** is an agent with seven tools. It can look up an order, calculate statistics, run the model, compare shipping modes, search documents, or write its own SQL. Those queries are checked first and run on a read-only connection with a time limit, so a bad one cannot change the data.

**Document search** combines vector search (Chroma) with keyword search (BM25), then uses a small reranking model to put the best passages first. On 34 test questions, reranking raised the share with the answer in the top five from 82% to 94%. Those questions also guided the tuning, so treat the number as optimistic. Details are in the [retrieval evaluation](reports/rag_evaluation.md).

## Results, and what they really mean

On 13,068 orders the model had never seen:

| ROC-AUC | Precision | Recall |
|---|---|---|
| 0.779 | 90% | 59% |

Those numbers look better than they are. Breaking the data down by shipping mode shows why:

| Shipping mode | Promised | Actually took | Late |
|---|---|---|---|
| Same Day | 0 days | 0 if ordered before noon, otherwise 1 | 48% |
| First Class | 1 day | Always 2 | 100% |
| Second Class | 2 days | 2 to 6 | 80% |
| Standard Class | 4 days | 2 to 6 | 40% |

The model learned these patterns well, including the noon cutoff. But within Second Class and Standard Class, about 80% of all orders, delivery times are spread evenly and the model does no better than guessing. The dataset is probably partly synthetic.

So this is a good place to explore delay prediction, not something to reroute real parcels with. That would take live data such as carrier scans, traffic and weather. The [model audit](reports/phase_3_4_integrity_audit.md) goes through all of this in detail.

## Project layout

```
backend/      FastAPI app, with the assistant in backend/app/ai
frontend/     React and TypeScript dashboard (design system in frontend/DESIGN.md)
src/          Data cleaning, feature engineering and model code
scripts/      Training and evaluation
models/       Trained models
data/         Prepared dataset (see data/README.md)
knowledge/    Operations guide the assistant can cite
evaluation/   Test questions for document search
reports/      Analysis and evaluation reports
notebooks/    Data exploration
tests/        Data pipeline and model tests
```

## Running the tests

With the virtual environment activated:

```bash
pip install -r requirements.txt
python -m pytest backend/tests
python -m pytest tests
```

A few pipeline tests need the original dataset and are skipped without it. [data/README.md](data/README.md) explains how to get it.

## Other ways to run it

- **PostgreSQL:** set the `DB_*` values in `.env`. Tables and data are created on first start.
- **Docker:** `docker compose up --build` starts the database, backend and frontend at http://localhost:3000.

## Credits

The data comes from [DataCo Smart Supply Chain for Big Data Analysis](https://data.mendeley.com/datasets/8gx2fvg2k6/5) by Fabian Constante, Fernando Silva and António Pereira, licensed under CC BY 4.0. The files in `data/features` are a cleaned version with one row per order.

The code is released under the [MIT License](LICENSE).
