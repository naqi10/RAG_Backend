import os
from dotenv import load_dotenv
from ..utils.logger import logger

# Load .env once at startup (safe even if already loaded)
load_dotenv()

try:
    from langchain_groq import ChatGroq
except ImportError:
    ChatGroq = None

try:
    from langchain_openai import ChatOpenAI
except ImportError:
    ChatOpenAI = None


def get_llm(model: str = "llama-3.1-8b-instant", temperature: float = 0.0):
    """
    Returns a langchain-compatible chat LLM.
    Prefers Groq if GROQ_API_KEY present, else tries OpenAI.
    """
    groq_key = os.getenv("GROQ_API_KEY")
    openai_key = os.getenv("OPENAI_API_KEY")

    if groq_key and ChatGroq:
        logger.info(f"Using Groq Chat model ({model})")
        return ChatGroq(
            groq_api_key=groq_key,
            model=model,
            temperature=temperature,
        )

    elif openai_key and ChatOpenAI:
        logger.info("Using OpenAI Chat model (gpt-4o-mini)")
        return ChatOpenAI(
            api_key=openai_key,
            model="gpt-4o-mini",
            temperature=temperature,
        )

    else:
        raise RuntimeError(
            "No GROQ_API_KEY or OPENAI_API_KEY found in environment. "
            "Please check your .env file and make sure it's loaded."
        )
