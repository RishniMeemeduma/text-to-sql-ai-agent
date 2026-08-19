# Text-to-SQL AI Agent

Query a MySQL database using plain English. This agent converts natural language questions into SQL, executes them, and explains the results — built with **LangChain's SQL agent toolkit** and **IBM Granite** on **watsonx.ai**.

```
python app.py --prompt "Which artist has the most albums?"
```

The agent runs a ReAct loop: it inspects the database schema, writes a SQL query, executes it, observes the result, and retries if the query fails — all autonomously.

## How it works

1. **Schema discovery** — the LangChain SQL toolkit lists tables and pulls `CREATE TABLE` statements plus sample rows into the prompt.
2. **Reasoning (ReAct)** — the LLM alternates between *Thought → Action → Observation* steps to decide which tables to query and how.
3. **SQL generation & execution** — the generated query runs against MySQL via SQLAlchemy.
4. **Answer synthesis** — the agent turns the raw result into a natural language answer.

## Stack

| Component | Technology |
|---|---|
| LLM | IBM Granite (`ibm/granite-4-h-small`) on watsonx.ai |
| Agent framework | LangChain SQL agent (zero-shot ReAct) |
| Database | MySQL (Chinook sample database) |
| Driver | mysql-connector-python + SQLAlchemy |

## Setup

```bash
git clone https://github.com/RishniMeemeduma/text-to-sql-ai-agent.git
cd text-to-sql-ai-agent

python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env
# edit .env with your watsonx.ai and MySQL credentials
```

You'll need:
- Access to [IBM watsonx.ai](https://www.ibm.com/watsonx) (an API key and project ID, unless running inside a hosted lab that authenticates automatically)
- A running MySQL instance with the [Chinook sample database](https://github.com/lerocha/chinook-database) (or point it at your own database via `.env`)

## Usage

```bash
python app.py --prompt "How many customers are from Brazil?"
python app.py --prompt "List the top 5 best-selling tracks"
python app.py --prompt "What is the total revenue per country?"
```

With `verbose=True` you'll see the full reasoning trace — the agent's thoughts, the SQL it writes, and the observations it gets back.

## Limitations & scaling notes

This works well for small, bounded schemas. Scaling it to large production databases requires more:

- **Schema size is the bottleneck, not row count.** The toolkit injects table schemas into the prompt, which breaks down beyond a few dozen tables. The fix is schema *retrieval* (embedding table descriptions and retrieving only relevant ones per question) rather than schema dumping.
- **Guardrails are essential.** Use a read-only database user, statement timeouts, and row limits — nothing stops an agent from generating `SELECT *` on a billion-row table.
- **Token budget.** A ReAct agent needs headroom to reason across multiple steps; increase `MAX_NEW_TOKENS` for complex questions.
- **Temperature 0** is recommended for SQL generation to reduce non-determinism.

## Roadmap

- [ ] Schema retrieval over a vector store for large databases
- [ ] Query guardrails (row limits, read-only enforcement)
- [ ] Support for PostgreSQL and SQLite

## License

MIT
