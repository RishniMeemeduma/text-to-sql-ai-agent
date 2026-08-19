"""Text-to-SQL AI Agent.

Converts natural language questions into SQL queries and executes them
against a MySQL database, using IBM watsonx.ai (Granite) and LangChain's
SQL agent toolkit with a ReAct loop.

Usage:
    python app.py --prompt "Which artist has the most albums?"
"""

import argparse
import os
import warnings

from dotenv import load_dotenv


def _suppress_warnings() -> None:
    """Silence noisy library warnings for cleaner agent output."""
    warnings.warn = lambda *args, **kwargs: None
    warnings.filterwarnings("ignore")


_suppress_warnings()
load_dotenv()

from ibm_watsonx_ai.foundation_models import ModelInference
from ibm_watsonx_ai.metanames import GenTextParamsMetaNames as GenParams
from ibm_watson_machine_learning.foundation_models.extensions.langchain import (
    WatsonxLLM,
)
from langchain_community.utilities.sql_database import SQLDatabase
from langchain_community.agent_toolkits import create_sql_agent
from langchain.agents import AgentType

# --- LLM configuration -----------------------------------------------------

MODEL_ID = os.getenv("WATSONX_MODEL_ID", "ibm/granite-4-h-small")

PARAMETERS = {
    GenParams.MAX_NEW_TOKENS: int(os.getenv("MAX_NEW_TOKENS", "256")),
    GenParams.TEMPERATURE: float(os.getenv("TEMPERATURE", "0")),
}

CREDENTIALS = {
    "url": os.getenv("WATSONX_URL", "https://us-south.ml.cloud.ibm.com"),
}

# Include the API key only if provided (some hosted lab environments
# authenticate automatically without one).
if os.getenv("WATSONX_APIKEY"):
    CREDENTIALS["apikey"] = os.environ["WATSONX_APIKEY"]

PROJECT_ID = os.getenv("WATSONX_PROJECT_ID", "skills-network")


def build_llm() -> WatsonxLLM:
    """Create the LangChain-compatible watsonx.ai LLM."""
    model = ModelInference(
        model_id=MODEL_ID,
        params=PARAMETERS,
        credentials=CREDENTIALS,
        project_id=PROJECT_ID,
    )
    return WatsonxLLM(model=model)


# --- Database configuration ------------------------------------------------


def build_database() -> SQLDatabase:
    """Connect to MySQL using credentials from environment variables."""
    username = os.environ["MYSQL_USERNAME"]
    password = os.environ["MYSQL_PASSWORD"]
    host = os.environ["MYSQL_HOST"]
    port = os.getenv("MYSQL_PORT", "3306")
    database = os.getenv("MYSQL_DATABASE", "Chinook")

    uri = f"mysql+mysqlconnector://{username}:{password}@{host}:{port}/{database}"
    return SQLDatabase.from_uri(uri)


# --- Agent -----------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ask a MySQL database questions in natural language."
    )
    parser.add_argument(
        "--prompt",
        type=str,
        help="natural language question, e.g. --prompt \"How many albums are there?\"",
    )
    args = parser.parse_args()

    if not args.prompt:
        print("please provide a prompt using the --prompt argument")
        return

    llm = build_llm()
    db = build_database()

    agent_executor = create_sql_agent(
        llm=llm,
        db=db,
        verbose=True,
        handle_parsing_errors=True,
        agent_type=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
    )

    agent_executor.invoke(args.prompt)


if __name__ == "__main__":
    main()
