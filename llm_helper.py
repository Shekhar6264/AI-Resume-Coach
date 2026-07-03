import os
import logging

logger = logging.getLogger(__name__)

_llm_instance = None
_llm_provider = None


def get_llm():
    global _llm_instance, _llm_provider

    if _llm_instance is not None:
        return _llm_instance

    groq_key = os.getenv("GROQ_API_KEY")
    gemini_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")

    if groq_key:
        try:
            from langchain_groq import ChatGroq
        except ImportError as exc:
            logger.error("Missing langchain_groq dependency: %s", exc)
            return None

        _llm_instance = ChatGroq(
            model="llama-3.3-70b-versatile",
            temperature=0,
            api_key=groq_key,
        )
        _llm_provider = "Groq (Llama-3.3-70B)"

    elif gemini_key:
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI
        except ImportError as exc:
            logger.error("Missing langchain_google_genai dependency: %s", exc)
            return None

        _llm_instance = ChatGoogleGenerativeAI(
            model="gemini-1.5-flash",
            temperature=0,
            google_api_key=gemini_key,
        )
        _llm_provider = "Google Gemini (gemini-1.5-flash)"

    else:
        _llm_provider = None
        logger.warning("No API key found – LLM unavailable")

    return _llm_instance


def get_llm_provider_name():
    get_llm()
    return _llm_provider
