import os
import logging
import uuid

from langchain_core.prompts import PromptTemplate

logger = logging.getLogger(__name__)

interview_question_prompt = """\
Role: You are an intelligent interview coach.

Task: Based on the candidate resume text below, generate a set of interview questions for the requested interview mode.

Resume Text:
{resume_text}

Interview Mode: {mode}

Run ID: {run_id}

Requirements:
- Generate {question_count} questions.
- Include at least one behavioral question.
- Include technical questions directly related to resume skills and technologies.
- If the resume mentions specific frameworks or languages, ask for those.
- Return questions as a numbered list, starting each with "Question 1:", "Question 2:", etc.
- Provide a fresh and varied question set each time, avoiding repetition from prior sessions.
"""

interview_answer_evaluation_prompt = """\
Role: You are an interview evaluation expert.

Task: Evaluate the candidate answer to the question below.

Question:
{question}

Answer:
{answer}

Criteria:
- Technical accuracy
- Communication
- Confidence
- Clarity
- Structure

Return a short summary with:
- Technical Accuracy score 0-100
- Communication score 0-100
- Confidence score 0-100
- Clarity score 0-100
- Strengths
- Weaknesses
- Better answer example
- Improvement suggestions

Avoid labeling the response simply as "correct" or "wrong"; instead, provide constructive, balanced feedback on the candidate's answer.
If the answer is incomplete, describe what is missing or unclear rather than using binary language.
Keep the feedback professional and coaching-oriented.
"""

question_template = PromptTemplate(
    input_variables=["resume_text", "mode", "question_count", "run_id"],
    template=interview_question_prompt,
)

evaluation_template = PromptTemplate(
    input_variables=["question", "answer"],
    template=interview_answer_evaluation_prompt,
)


def generate_interview_questions(resume_text: str, mode: str) -> str:
    try:
        from llm_helper import get_llm
    except ImportError:
        logger.error("Unable to import get_llm from llm_helper for interview coach")
        return "⚠️ Internal error: LLM helper unavailable."

    question_count = 10 if mode.strip().lower() == "technical" else 6
    run_id = uuid.uuid4().hex
    llm = None

    if mode.strip().lower() == "technical":
        groq_key = os.getenv("GROQ_API_KEY")
        gemini_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if groq_key:
            try:
                from langchain_groq import ChatGroq
            except ImportError as exc:
                logger.error("Missing langchain_groq dependency: %s", exc)
            else:
                llm = ChatGroq(
                    model="llama-3.3-70b-versatile",
                    temperature=0.6,
                    api_key=groq_key,
                )
        elif gemini_key:
            try:
                from langchain_google_genai import ChatGoogleGenerativeAI
            except ImportError as exc:
                logger.error("Missing langchain_google_genai dependency: %s", exc)
            else:
                llm = ChatGoogleGenerativeAI(
                    model="gemini-1.5-flash",
                    temperature=0.6,
                    google_api_key=gemini_key,
                )

    if llm is None:
        llm = get_llm()

    if llm is None:
        return (
            "⚠️ No LLM API key configured. Please set `GROQ_API_KEY`, `GEMINI_API_KEY`, or `OPENAI_API_KEY` in a .env file."
        )

    chain = question_template | llm
    result = chain.invoke({
        "resume_text": resume_text,
        "mode": mode,
        "question_count": question_count,
        "run_id": run_id,
    })
    if hasattr(result, "content"):
        return result.content
    return str(result)


def evaluate_interview_answer(question: str, answer: str) -> str:
    try:
        from llm_helper import get_llm
    except ImportError:
        logger.error("Unable to import get_llm from llm_helper for interview coach")
        return "⚠️ Internal error: LLM helper unavailable."

    llm = get_llm()
    if llm is None:
        return (
            "⚠️ No LLM API key configured. Please set `GROQ_API_KEY`, `GEMINI_API_KEY`, or `OPENAI_API_KEY` in a .env file."
        )

    chain = evaluation_template | llm
    result = chain.invoke({"question": question, "answer": answer})
    if hasattr(result, "content"):
        return result.content
    return str(result)


def transcribe_audio_file(audio_path: str) -> str:
    try:
        import openai
    except ImportError:
        logger.error("OpenAI SDK not installed for audio transcription")
        return "⚠️ Audio transcription service unavailable. Install the OpenAI Python SDK to enable this feature."

    openai_api_key = os.getenv("OPENAI_API_KEY")
    if not openai_api_key:
        return "⚠️ Audio transcription requires OPENAI_API_KEY. Set it in your .env file and restart the app."

    try:
        openai.api_key = openai_api_key
        with open(audio_path, "rb") as audio_file:
            transcript = openai.Audio.transcribe("whisper-1", audio_file)
        return transcript.get("text", "")
    except Exception as exc:
        logger.error("Audio transcription failed: %s", exc)
        return f"⚠️ Audio transcription failed: {exc}" 
