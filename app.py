import os
import re
import uuid
import shutil
import logging

from flask import Flask, request, render_template, redirect, url_for, session, jsonify
from werkzeug.utils import secure_filename
from dotenv import load_dotenv

# PDF extraction
try:
    import pdfplumber
except ImportError:
    pdfplumber = None

try:
    import PyPDF2
except ImportError:
    PyPDF2 = None

# LangChain – modern imports (v1.3+)
try:
    from langchain_core.prompts import PromptTemplate
except ImportError:
    PromptTemplate = None

try:
    from langchain_text_splitters import CharacterTextSplitter
except ImportError:
    CharacterTextSplitter = None

try:
    from langchain_community.vectorstores import FAISS
except ImportError:
    FAISS = None

try:
    from langchain_huggingface import HuggingFaceEmbeddings
except ImportError:
    HuggingFaceEmbeddings = None

try:
    from langchain_classic.chains import RetrievalQA
except ImportError:
    RetrievalQA = None

from company_research import generate_company_research_report
from interview_coach import (
    generate_interview_questions,
    evaluate_interview_answer,
    evaluate_interview_answer_legacy,
    InterviewConfig,
    InterviewSessionState,
    generate_question_bank,
    select_questions_for_session,
    generate_follow_ups,
    evaluate_interview_answer as evaluate_interview_answer_new,
    update_adaptive_state,
    generate_final_report,
    Question
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET_KEY", os.urandom(32).hex())

UPLOAD_FOLDER = "uploads"
VECTOR_INDEX_FOLDER = "vector_index"
ALLOWED_EXTENSIONS = {".pdf"}
MAX_CONTENT_LENGTH = 10 * 1024 * 1024  # 10 MB

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(VECTOR_INDEX_FOLDER, exist_ok=True)

# ---------------------------------------------------------------------------
# LLM Initialisation (supports Groq → OpenAI fallback)
# ---------------------------------------------------------------------------
_llm_instance = None
_llm_provider = None


def get_llm():
    global _llm_instance, _llm_provider

    if _llm_instance is not None:
        return _llm_instance

    groq_key = os.getenv("GROQ_API_KEY")
    gemini_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")

    if groq_key:
        from langchain_groq import ChatGroq

        _llm_instance = ChatGroq(
            model="llama-3.3-70b-versatile",
            temperature=0,
            api_key=groq_key,
        )
        _llm_provider = "Groq (Llama-3.3-70B)"

    elif gemini_key:
        from langchain_google_genai import ChatGoogleGenerativeAI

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
    """Return a human-readable name for the active LLM provider."""
    get_llm()  # ensure initialised
    return _llm_provider


# ---------------------------------------------------------------------------
# Embeddings & Text Splitter (singleton – expensive to construct)
# ---------------------------------------------------------------------------
_embeddings = None


def get_embeddings():
    global _embeddings
    if HuggingFaceEmbeddings is None:
        raise RuntimeError(
            "HuggingFaceEmbeddings is unavailable because the langchain_huggingface package is not installed."
        )
    if _embeddings is None:
        _embeddings = HuggingFaceEmbeddings()
    return _embeddings


if CharacterTextSplitter is None:
    text_splitter = None
else:
    text_splitter = CharacterTextSplitter(
        separator="\n",
        chunk_size=2000,
        chunk_overlap=200,
        length_function=len,
    )

# In-memory cache for loaded FAISS indices  { resume_id: FAISS }
_vector_cache: dict = {}

# ---------------------------------------------------------------------------
# PDF text extraction (pdfplumber primary, PyPDF2 fallback)
# ---------------------------------------------------------------------------


def extract_text_from_pdf(pdf_path: str) -> str:
    """Extract text from a PDF file. Uses pdfplumber (superior formatting)
    with a PyPDF2 fallback."""
    text = ""
    if pdfplumber is not None:
        try:
            with pdfplumber.open(pdf_path) as pdf:
                for page in pdf.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + "\n"
        except Exception as exc:
            logger.warning("pdfplumber failed (%s), falling back to PyPDF2", exc)
            text = ""
    else:
        logger.warning("pdfplumber is not installed; using PyPDF2 for PDF extraction.")

    # Fallback to PyPDF2 if pdfplumber yielded nothing useful
    if not text.strip() and PyPDF2 is not None:
        try:
            with open(pdf_path, "rb") as f:
                reader = PyPDF2.PdfReader(f)
                for page in reader.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + "\n"
        except Exception as exc:
            logger.error("PyPDF2 also failed: %s", exc)
    elif not text.strip():
        logger.error("No PDF parser installed for PDF extraction. Install pdfplumber or PyPDF2.")

    return text.strip()


# ---------------------------------------------------------------------------
# Prompt template (LCEL-compatible)
# ---------------------------------------------------------------------------
resume_summary_template = """\
Role: You are an AI Career Coach and Resume Evaluation Expert.

Task: Given the candidate's resume, provide a **comprehensive, structured analysis** that covers:

## 📋 Career Objective
Summarise the candidate's stated or inferred career direction.

## 💡 Key Skills & Technical Expertise
List the most impactful technical and soft skills found in the resume.

## 💼 Professional Experience Highlights
Identify and evaluate the most notable roles and contributions.

## 🎓 Educational Background
Summarise degrees, certifications, and relevant coursework.

## 🏆 Notable Achievements
Call out quantifiable accomplishments, awards, or recognitions.

## ✅ Strengths (SWOT)
List 3-5 clear strengths evidenced by the resume.

## ⚠️ Weaknesses / Gaps (SWOT)
List 3-5 areas where the resume could improve.

## 🚀 Recommendations
Provide 3-5 actionable suggestions to strengthen the resume and career trajectory.

---
Resume Content:
{resume}
"""

resume_prompt = PromptTemplate(
    input_variables=["resume"],
    template=resume_summary_template,
)


def run_resume_analysis(resume_text: str) -> str:
    """Run the resume analysis chain using LCEL pipe syntax."""
    llm = get_llm()
    if llm is None:
        return (
            "⚠️ No LLM API key configured. Please set `GROQ_API_KEY`, `GEMINI_API_KEY`, or "
            "`OPENAI_API_KEY` in a `.env` file and restart the server."
        )
    chain = resume_prompt | llm
    result = chain.invoke({"resume": resume_text})
    if hasattr(result, 'content'):
        return result.content
    return str(result)


# ---------------------------------------------------------------------------
# Vector-store Q&A
# ---------------------------------------------------------------------------


def _get_vector_index(resume_id: str):
    """Load (or return cached) FAISS index for a given resume."""
    if FAISS is None:
        raise RuntimeError(
            "FAISS is unavailable because the langchain_community package is not installed."
        )
    if resume_id in _vector_cache:
        return _vector_cache[resume_id]

    index_path = os.path.join(VECTOR_INDEX_FOLDER, resume_id)
    if not os.path.isdir(index_path):
        return None

    db = FAISS.load_local(
        index_path, get_embeddings(), allow_dangerous_deserialization=True
    )
    _vector_cache[resume_id] = db
    return db


def perform_qa(query: str, resume_id: str) -> str:
    """Retrieve relevant chunks and answer the user's question."""
    llm = get_llm()
    if llm is None:
        return "⚠️ No LLM configured. Set GROQ_API_KEY or GEMINI_API_KEY in .env."

    if FAISS is None or RetrievalQA is None:
        return (
            "⚠️ Vector Q&A is unavailable because required LangChain dependencies are not installed."
        )

    db = _get_vector_index(resume_id)
    if db is None:
        return "⚠️ No resume has been indexed yet. Please upload a resume first."

    retriever = db.as_retriever(search_type="similarity", search_kwargs={"k": 4})
    rqa = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
    )
    result = rqa.invoke(query)
    return result["result"]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _allowed_file(filename: str) -> bool:
    _, ext = os.path.splitext(filename)
    return ext.lower() in ALLOWED_EXTENSIONS


def _get_or_create_resume_id() -> str:
    """Return the current session's resume_id (or create a new one)."""
    if "resume_id" not in session:
        session["resume_id"] = uuid.uuid4().hex[:12]
    return session["resume_id"]


def _parse_interview_questions(output: str, max_questions: int = 10) -> list[str]:
    output = output.strip()
    if not output:
        return []

    question_pattern = re.compile(
        r"(?ms)^\s*(?:#{1,6}\s*)?(?:Question\s*\d+|Q\s*\d+|\d+\s*[\).:-])\s*(.*?)(?=^\s*(?:#{1,6}\s*)?(?:Question\s*\d+|Q\s*\d+|\d+\s*[\).:-])\s*|\Z)",
        re.IGNORECASE,
    )
    questions = [match.group(1).strip() for match in question_pattern.finditer(output) if match.group(1).strip()]

    if questions:
        return questions[:max_questions]

    # Fallback: split by blank lines or by numbered list markers if headings are missing.
    blocks = [block.strip() for block in re.split(r"\n\s*\n", output) if block.strip()]
    if len(blocks) == 1:
        numbered = re.split(r"(?m)^\s*\d+\s*[\).:-]\s*", output)
        candidates = [block.strip() for block in numbered if block.strip()]
        if len(candidates) > 1:
            return candidates[:max_questions]
    return blocks[:max_questions]


def _reset_interview_session():
    session["interview_questions"] = []
    session["interview_mode"] = ""
    session["current_question_index"] = 0
    session["interview_history"] = []
    session["awaiting_next"] = False
    session["interview_complete"] = False
    session["interview_final_report"] = None
    session.pop("interview_session_state", None)
    session.pop("interview_resume_text", None)
    session.pop("interview_question_bank_stats", None)


def _strip_markdown(text: str) -> str:
    text = re.sub(r"(?m)^#{1,6}\s*", "", text)
    text = re.sub(r"\*\*|__|\*|_", "", text)
    text = re.sub(r"\u2022", "-", text)
    return text.strip()


def _extract_score(text: str, key: str) -> int:
    match = re.search(rf"{re.escape(key)}.*?score\s*[:\-]?\s*(\d{{1,3}})", text, re.IGNORECASE)
    return int(match.group(1)) if match else 0


def _parse_bullets(text: str) -> list[str]:
    if not text:
        return []
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    bullets = []
    for line in lines:
        list_item = re.match(r"^[\*\-\u2022]\s*(.+)$", line)
        if list_item:
            bullets.append(list_item.group(1).strip())
            continue
        numbered_item = re.match(r"^\d+[\).]\s*(.+)$", line)
        if numbered_item:
            bullets.append(numbered_item.group(1).strip())
            continue
        bullets.append(line)
    return bullets


def _extract_section(text: str, headings: list[str]) -> str:
    heading_pattern = r"|".join(re.escape(name) for name in headings)
    regex = re.compile(
        rf"(?ms)^(?:#+\s*)?(?:{heading_pattern})\s*[:\-]?\s*(.*?)(?=^\s*(?:#+\s*)?(?:Strengths|Weaknesses|Weak Areas|Better answer example|Better answer|Improvement suggestions?|Technical Accuracy|Communication|Confidence|Clarity|Overall Score|Hiring Recommendation)\s*[:\-]?\s*$|\Z)",
        re.IGNORECASE | re.MULTILINE,
    )
    match = regex.search(text)
    return match.group(1).strip() if match else ""


def _extract_introduction(text: str) -> str:
    split_point = re.split(
        r"(?mi)^\s*(?:#+\s*)?(Strengths|Weaknesses|Weak Areas|Better answer example|Better answer|Improvement suggestions?|Technical Accuracy|Communication|Confidence|Clarity|Overall Score|Hiring Recommendation)\s*[:\-]?\s*$",
        text,
        maxsplit=1,
    )
    return split_point[0].strip() if split_point else text.strip()


def _parse_interview_evaluation(evaluation: str) -> dict:
    cleaned = _strip_markdown(evaluation)
    return {
        "technical_accuracy": _extract_score(cleaned, "Technical Accuracy") or _extract_score(cleaned, "Technical"),
        "communication": _extract_score(cleaned, "Communication"),
        "confidence": _extract_score(cleaned, "Confidence"),
        "clarity": _extract_score(cleaned, "Clarity"),
        "summary": _extract_introduction(cleaned),
        "strengths": _parse_bullets(_extract_section(cleaned, ["Strengths"])),
        "weaknesses": _parse_bullets(_extract_section(cleaned, ["Weaknesses", "Weak Areas"])),
        "better_answer": _extract_section(cleaned, ["Better answer example", "Better answer"]),
        "improvement_suggestions": _parse_bullets(_extract_section(cleaned, ["Improvement suggestions", "Improvement suggestion"])),
    }


def _parse_final_report_text(report_text) -> dict:
    if isinstance(report_text, dict):
        return report_text
    cleaned = _strip_markdown(report_text)
    return {
        "overall_score": _extract_score(cleaned, "Overall Score"),
        "technical_score": _extract_score(cleaned, "Technical Score") or _extract_score(cleaned, "Technical"),
        "communication_score": _extract_score(cleaned, "Communication Score"),
        "confidence_score": _extract_score(cleaned, "Confidence Score"),
        "clarity_score": _extract_score(cleaned, "Clarity Proxy Score") or _extract_score(cleaned, "Clarity"),
        "strong_areas": _parse_bullets(_extract_section(cleaned, ["Strong Areas", "Strengths"])),
        "weak_areas": _parse_bullets(_extract_section(cleaned, ["Weak Areas", "Weaknesses"])),
        "improvement_plan": _extract_section(cleaned, ["Improvement Plan"]),
        "hiring_recommendation": _extract_section(cleaned, ["Hiring Recommendation"]),
        "mode": report_text and report_text.split("—")[-1].strip() if "—" in report_text else "",
    }


def _build_interview_state() -> dict:
    interview_history = session.get("interview_history", [])
    interview_mode = session.get("interview_mode", "")
    questions = session.get("interview_questions", [])
    current_index = session.get("current_question_index", 0)
    awaiting_next = session.get("awaiting_next", False)
    interview_complete = session.get("interview_complete", False)
    final_report = session.get("interview_final_report")
    current_question = None

    resume_file_present = (
        "resume_filename" in session
        and os.path.exists(
            os.path.join(app.config["UPLOAD_FOLDER"], session.get("resume_id", ""), session["resume_filename"])
        )
    )

    if questions and not resume_file_present:
        _reset_interview_session()
        interview_history = []
        questions = []
        current_index = 0
        awaiting_next = False
        interview_complete = False
        final_report = None
        current_question = None
    elif questions and 0 <= current_index < len(questions):
        current_question = questions[current_index]

    total_questions = len(questions)
    progress_percent = int(((current_index + 1) / total_questions) * 100) if total_questions else 0
    current_feedback = None
    if interview_history:
        latest = interview_history[-1]
        current_feedback = latest.get("evaluation_data")

    return {
        "interview_report": None,
        "interview_history": interview_history,
        "interview_mode": interview_mode,
        "questions": questions,
        "current_question": current_question,
        "current_index": current_index,
        "total_questions": total_questions,
        "progress_percent": progress_percent,
        "awaiting_next": awaiting_next,
        "interview_complete": interview_complete,
        "final_report": final_report,
        "current_feedback": current_feedback,
    }


def _process_interview_action(form_data) -> dict:
    state = _build_interview_state()
    interview_report = None
    questions = state["questions"]
    current_index = state["current_index"]
    interview_mode = state["interview_mode"]
    interview_history = state["interview_history"]

    action = form_data.get("action", "start")

    if action == "start":
        resume_file = request.files.get("resume_file")
        mode = form_data.get("mode", "Mixed")
        resume_text = ""
        if resume_file and resume_file.filename:
            if _allowed_file(resume_file.filename):
                resume_id = _get_or_create_resume_id()
                upload_dir = os.path.join(app.config["UPLOAD_FOLDER"], resume_id)
                os.makedirs(upload_dir, exist_ok=True)
                filename = secure_filename(resume_file.filename)
                file_path = os.path.join(upload_dir, filename)
                resume_file.save(file_path)
                resume_text = extract_text_from_pdf(file_path)
                session["resume_filename"] = filename
            else:
                interview_report = "⚠️ Only PDF resumes are supported for the interview coach."
        else:
            if "resume_id" in session and "resume_filename" in session:
                resume_path = os.path.join(
                    app.config["UPLOAD_FOLDER"], session["resume_id"], session["resume_filename"]
                )
                if os.path.exists(resume_path):
                    resume_text = extract_text_from_pdf(resume_path)

        if resume_text:
            _reset_interview_session()
            question_list_text = generate_interview_questions(resume_text, mode)
            question_count = 10 if mode.strip().lower() == "technical" else 6
            questions = _parse_interview_questions(question_list_text, max_questions=question_count)
            if not questions:
                questions = [question_list_text.strip()]
            session["interview_questions"] = questions
            session["interview_mode"] = mode
            session["current_question_index"] = 0
            session["interview_history"] = []
            session["awaiting_next"] = False
            session["interview_complete"] = False
            session["interview_final_report"] = None
            interview_history = []
            interview_mode = mode
            current_index = 0
            questions = session["interview_questions"]
            interview_report = None
        elif interview_report is None:
            interview_report = "Please upload a resume or use the previously uploaded resume to start the interview coach."

    elif action == "answer":
        answer_text = form_data.get("answer_text", "").strip()
        if not questions or current_index is None or current_index >= len(questions):
            interview_report = "No active interview session found. Start a new interview to continue."
        elif not answer_text:
            interview_report = "Please type or transcribe your answer before submitting."
        else:
            question = questions[current_index]
            evaluation = evaluate_interview_answer_legacy(question, answer_text)
            parsed_evaluation = _parse_interview_evaluation(evaluation)
            interview_history.append(
                {
                    "question": question,
                    "answer": answer_text,
                    "evaluation_data": parsed_evaluation,
                }
            )
            session["interview_history"] = interview_history
            session["awaiting_next"] = True
            interview_report = evaluation
            if current_index == len(questions) - 1:
                session["interview_complete"] = True
                session["awaiting_next"] = False
                final_report = summarize_interview_report(interview_history, interview_mode)
                session["interview_final_report"] = final_report

    elif action == "next":
        if questions and current_index < len(questions) - 1:
            current_index += 1
            session["current_question_index"] = current_index
            session["awaiting_next"] = False
            interview_report = None
        else:
            interview_report = "No further questions. Complete the interview to view your final report."

    elif action == "reset":
        _reset_interview_session()
        interview_history = []
        questions = []
        current_question = None
        interview_mode = ""
        current_index = 0
        interview_report = "Interview session has been reset. Upload a resume to start again."

    state = _build_interview_state()
    state["interview_report"] = interview_report
    return state


def _process_interview_state_for_template(state: dict) -> dict:
    state["current_feedback"] = state["interview_history"][-1].get("evaluation_data") if state["interview_history"] else None
    state["progress_percent"] = int(((state["current_index"] + 1) / state["total_questions"]) * 100) if state["total_questions"] else 0
    return state


def _parse_int(value, default: int, minimum: int, maximum: int) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        parsed = default
    return max(minimum, min(maximum, parsed))


def _large_question_bank_distribution() -> dict:
    return {
        "technical": 20,
        "project": 20,
        "resume": 20,
        "behavioral": 10,
        "hr": 10,
        "system_design": 10,
    }


def _selection_distribution(mode: str, question_count: int) -> dict:
    mode_key = (mode or "Mixed").strip().lower()
    presets = {
        "technical": {"technical": 5, "project": 2, "resume": 1, "behavioral": 1, "hr": 1},
        "project": {"project": 5, "technical": 2, "resume": 2, "behavioral": 1},
        "resume": {"resume": 5, "project": 2, "technical": 1, "behavioral": 1, "hr": 1},
        "hr": {"hr": 4, "behavioral": 4, "resume": 1, "project": 1},
        "system design": {"system_design": 5, "technical": 2, "project": 2, "behavioral": 1},
        "mixed": {"resume": 2, "project": 2, "technical": 2, "behavioral": 2, "hr": 1, "system_design": 1},
    }
    base = presets.get(mode_key, presets["mixed"]).copy()
    total = sum(base.values()) or 1
    scaled = {key: max(0, round(value * question_count / total)) for key, value in base.items()}

    while sum(scaled.values()) < question_count:
        key = max(base, key=base.get)
        scaled[key] = scaled.get(key, 0) + 1
    while sum(scaled.values()) > question_count:
        key = max(scaled, key=scaled.get)
        if scaled[key] > 0:
            scaled[key] -= 1
        else:
            break
    return {key: value for key, value in scaled.items() if value > 0}


def _current_enhanced_interview_question(session_state: InterviewSessionState):
    if session_state.follow_up_queue:
        return session_state.follow_up_queue[0]
    if session_state.current_question_index < len(session_state.selected_questions):
        return session_state.selected_questions[session_state.current_question_index]
    return None


def _finish_enhanced_interview_if_needed(session_state: InterviewSessionState, resume_text: str) -> None:
    if session_state.interview_complete:
        return
    no_main_questions_left = session_state.current_question_index >= len(session_state.selected_questions)
    no_follow_ups_left = not session_state.follow_up_queue
    if no_main_questions_left and no_follow_ups_left:
        session_state.interview_complete = True
        session_state.final_report = generate_final_report(
            session_state.interview_history,
            session_state.config,
            resume_text,
        )


def _get_current_resume_text() -> str:
    if "resume_id" not in session or "resume_filename" not in session:
        return ""
    resume_path = os.path.join(
        app.config["UPLOAD_FOLDER"], session["resume_id"], session["resume_filename"]
    )
    if not os.path.exists(resume_path):
        return ""
    return extract_text_from_pdf(resume_path)


def summarize_interview_report(interview_history: list[dict], interview_mode: str) -> dict:
    technical_scores = []
    communication_scores = []
    confidence_scores = []
    clarity_scores = []
    strengths = []
    weaknesses = []
    improvements = []

    for item in interview_history:
        eval_data = item.get("evaluation_data") or {}
        
        tech = eval_data.get("technical_accuracy")
        if tech is not None and isinstance(tech, (int, float)):
            technical_scores.append(int(tech))
            
        comm = eval_data.get("communication")
        if comm is not None and isinstance(comm, (int, float)):
            communication_scores.append(int(comm))
            
        conf = eval_data.get("confidence")
        if conf is not None and isinstance(conf, (int, float)):
            confidence_scores.append(int(conf))
            
        clar = eval_data.get("clarity")
        if clar is not None and isinstance(clar, (int, float)):
            clarity_scores.append(int(clar))

        strengths.extend(eval_data.get("strengths") or [])
        weaknesses.extend(eval_data.get("weaknesses") or [])
        improvements.extend(eval_data.get("improvement_suggestions") or [])

    def avg(values: list[int]) -> int:
        return int(sum(values) / len(values)) if values else 0

    technical = avg(technical_scores)
    communication = avg(communication_scores)
    confidence = avg(confidence_scores)
    clarity = avg(clarity_scores) or int((technical + communication + confidence) / 3) if (technical or communication or confidence) else 0
    overall = int((technical + communication + confidence + clarity) / 4) if clarity else int((technical + communication + confidence) / 3) if (technical or communication or confidence) else 0

    hiring_recommendation = ""
    if overall >= 80:
        hiring_recommendation = "Strong fit. Recommend advancing to the next interview stage."
    elif overall >= 60:
        hiring_recommendation = "Potential fit. Recommend targeted coaching and a second screening interview."
    else:
        hiring_recommendation = "Needs improvement. Focus on strengthening technical knowledge and communication before reapplying."

    return {
        "overall_score": overall,
        "technical_score": technical,
        "communication_score": communication,
        "confidence_score": confidence,
        "clarity_score": clarity,
        "strong_areas": strengths or ["No clear strengths were extracted from the responses."],
        "weak_areas": weaknesses or ["No significant weaknesses were extracted from the responses."],
        "improvement_plan": improvements or ["Provide more concise, structured responses with clearer examples and stronger context."],
        "hiring_recommendation": hiring_recommendation,
        "mode": interview_mode,
    }



@app.route("/api/interview-coach", methods=["POST"])
def interview_coach_api():
    response_state = _process_interview_action(request.form)
    response_state = _process_interview_state_for_template(response_state)
    return jsonify(response_state)


# =============================================================================
# NEW ENHANCED INTERVIEW COACH API ENDPOINTS
# =============================================================================

@app.route("/api/interview-coach/start", methods=["POST"])
def interview_coach_start():
    """Start a new interview session with full configuration."""
    try:
        data = request.get_json(silent=True) or request.form
        
        # Get resume text
        resume_text = ""
        resume_file = request.files.get("resume_file")
        if resume_file and resume_file.filename:
            if not _allowed_file(resume_file.filename):
                return jsonify({"error": "Only PDF resumes are supported for the interview coach."}), 400
            resume_id = _get_or_create_resume_id()
            upload_dir = os.path.join(app.config["UPLOAD_FOLDER"], resume_id)
            os.makedirs(upload_dir, exist_ok=True)
            filename = secure_filename(resume_file.filename)
            resume_path = os.path.join(upload_dir, filename)
            resume_file.save(resume_path)
            resume_text = extract_text_from_pdf(resume_path)
            session["resume_filename"] = filename

        if not resume_text and "resume_id" in session and "resume_filename" in session:
            resume_path = os.path.join(
                app.config["UPLOAD_FOLDER"], session["resume_id"], session["resume_filename"]
            )
            if os.path.exists(resume_path):
                resume_text = extract_text_from_pdf(resume_path)
        
        if not resume_text:
            return jsonify({"error": "No resume found. Please upload a resume first."}), 400
        
        # Parse configuration
        question_count = _parse_int(data.get("question_count", 10), 10, 5, 20)
        config = InterviewConfig(
            mode=data.get("mode", "Mixed"),
            personality=data.get("personality", "Standard"),
            difficulty=data.get("difficulty", "Mixed"),
            company=data.get("company", "Generic"),
            question_count=question_count,
            distribution=_selection_distribution(data.get("mode", "Mixed"), question_count),
            session_seed=uuid.uuid4().hex[:12]
        )
        
        # Generate a large internal bank, then select a smaller randomized session set.
        bank_config = InterviewConfig(
            mode=config.mode,
            personality=config.personality,
            difficulty=config.difficulty,
            company=config.company,
            question_count=sum(_large_question_bank_distribution().values()),
            distribution=_large_question_bank_distribution(),
            session_seed=config.session_seed,
        )
        question_bank = generate_question_bank(resume_text, bank_config)
        
        # Select questions for session
        selected_questions = select_questions_for_session(question_bank, config)
        question_bank_stats = {cat: len(qs) for cat, qs in question_bank.items()}
        
        # Create session state
        session_state = InterviewSessionState(
            config=config,
            question_bank={},
            selected_questions=selected_questions,
            current_question_index=0,
            follow_up_queue=[],
            interview_history=[],
            performance_history=[],
            adaptive_state={"current_difficulty": "medium", "trend": "stable", "avg_score": 0},
            interview_complete=False,
            final_report=None
        )
        
        # Store in session
        session["interview_session_state"] = session_state.to_dict()
        session["interview_question_bank_stats"] = question_bank_stats
        
        # Return first question
        first_question = selected_questions[0] if selected_questions else None
        
        return jsonify({
            "success": True,
            "config": config.to_dict(),
            "total_questions": len(selected_questions),
            "current_question": first_question.to_dict() if first_question else None,
            "current_index": 0,
            "progress_percent": int((1 / len(selected_questions)) * 100) if selected_questions else 0,
            "question_bank_stats": question_bank_stats
        })
        
    except Exception as e:
        logger.error(f"Interview start error: {e}")
        return jsonify({"error": str(e)}), 500


@app.route("/api/interview-coach/answer", methods=["POST"])
def interview_coach_answer():
    """Submit an answer and get evaluation + follow-ups."""
    try:
        data = request.get_json(silent=True) or request.form
        answer_text = data.get("answer_text", "").strip()
        
        if not answer_text:
            return jsonify({"error": "Answer text is required"}), 400
        
        # Load session state
        session_data = session.get("interview_session_state")
        if not session_data:
            return jsonify({"error": "No active interview session"}), 400
        
        session_state = InterviewSessionState.from_dict(session_data)
        resume_text = _get_current_resume_text()
        config = session_state.config
        
        current_question = _current_enhanced_interview_question(session_state)
        if current_question is None:
            return jsonify({"error": "No current question"}), 400
        
        # Evaluate answer
        evaluation = evaluate_interview_answer_new(current_question, answer_text, resume_text, config)
        
        # Record in history
        history_entry = {
            "question": current_question.to_dict(),
            "answer": answer_text,
            "evaluation_data": evaluation,
            "question_category": current_question.category,
            "is_follow_up": current_question.is_follow_up
        }
        session_state.interview_history.append(history_entry)
        session_state.performance_history.append(evaluation)
        
        # Update adaptive state
        session_state.adaptive_state = update_adaptive_state(
            session_state.adaptive_state, evaluation, current_question
        )
        
        answered_follow_up = current_question.is_follow_up
        if answered_follow_up and session_state.follow_up_queue:
            session_state.follow_up_queue.pop(0)
        elif not answered_follow_up:
            session_state.current_question_index += 1

        # Generate follow-ups for main questions if warranted
        follow_ups = []
        if (not answered_follow_up) and evaluation.get("follow_up_warranted", False):
            follow_ups = generate_follow_ups(
                current_question, answer_text, resume_text, config, session_state.interview_history
            )
            session_state.follow_up_queue = follow_ups
        
        next_question = _current_enhanced_interview_question(session_state)
        _finish_enhanced_interview_if_needed(session_state, resume_text)
        
        # Save session
        session["interview_session_state"] = session_state.to_dict()
        
        # Prepare response
        response = {
            "success": True,
            "evaluation": evaluation,
            "current_question": current_question.to_dict(),
            "next_question": next_question.to_dict() if next_question else None,
            "current_index": session_state.current_question_index,
            "total_questions": len(session_state.selected_questions),
            "progress_percent": int(((session_state.current_question_index + 1) / len(session_state.selected_questions)) * 100) if session_state.selected_questions else 0,
            "follow_ups": [fu.to_dict() for fu in follow_ups],
            "has_follow_ups": len(session_state.follow_up_queue) > 0,
            "interview_complete": session_state.interview_complete,
            "adaptive_state": session_state.adaptive_state
        }
        
        if session_state.interview_complete:
            response["final_report"] = session_state.final_report
        
        return jsonify(response)
        
    except Exception as e:
        logger.error(f"Interview answer error: {e}")
        return jsonify({"error": str(e)}), 500


@app.route("/api/interview-coach/next", methods=["POST"])
def interview_coach_next():
    """Move to next question or follow-up."""
    try:
        session_data = session.get("interview_session_state")
        if not session_data:
            return jsonify({"error": "No active interview session"}), 400
        
        session_state = InterviewSessionState.from_dict(session_data)
        
        resume_text = _get_current_resume_text()
        next_question = _current_enhanced_interview_question(session_state)
        if next_question:
            session["interview_session_state"] = session_state.to_dict()
            return jsonify({
                "success": True,
                "current_question": next_question.to_dict(),
                "current_index": session_state.current_question_index,
                "total_questions": len(session_state.selected_questions),
                "progress_percent": int(((session_state.current_question_index + 1) / len(session_state.selected_questions)) * 100) if session_state.selected_questions else 0,
                "is_follow_up": next_question.is_follow_up,
                "follow_ups_remaining": len(session_state.follow_up_queue)
            })
        
        # No more questions
        _finish_enhanced_interview_if_needed(session_state, resume_text)
        session["interview_session_state"] = session_state.to_dict()
        return jsonify({
            "success": True,
            "interview_complete": True,
            "final_report": session_state.final_report,
            "message": "No more questions. Interview complete."
        })
        
    except Exception as e:
        logger.error(f"Interview next error: {e}")
        return jsonify({"error": str(e)}), 500


@app.route("/api/interview-coach/report", methods=["GET"])
def interview_coach_report():
    """Get the final interview report."""
    try:
        session_data = session.get("interview_session_state")
        if not session_data:
            return jsonify({"error": "No active interview session"}), 400
        
        session_state = InterviewSessionState.from_dict(session_data)
        
        if not session_state.interview_complete:
            return jsonify({"error": "Interview not yet complete"}), 400
        
        return jsonify({
            "success": True,
            "final_report": session_state.final_report,
            "interview_history": session_state.interview_history,
            "config": session_state.config.to_dict()
        })
        
    except Exception as e:
        logger.error(f"Interview report error: {e}")
        return jsonify({"error": str(e)}), 500


@app.route("/api/interview-coach/config-options", methods=["GET"])
def interview_coach_config_options():
    """Get available configuration options for the interview coach."""
    return jsonify({
        "modes": ["HR", "Technical", "Project", "Resume", "System Design", "Mixed"],
        "personalities": ["Friendly", "Standard", "Strict", "FAANG", "Startup"],
        "difficulties": ["Easy", "Medium", "Hard", "Mixed"],
        "companies": ["Google", "Amazon", "Microsoft", "Meta", "EA", "Uber", "Flipkart", "Oracle", "Salesforce", "Generic"],
        "default_distribution": {
            "resume": 2,
            "project": 3,
            "technical": 2,
            "behavioral": 1,
            "hr": 1,
            "follow_up": 1
        }
    })


@app.route("/api/interview-coach/reset", methods=["POST"])
def interview_coach_reset():
    _reset_interview_session()
    return jsonify({"success": True})


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@app.route("/")
def index():
    error = request.args.get("error")
    return render_template("index.html", error=error)


@app.route("/upload", methods=["POST"])
def upload_file():
    if "file" not in request.files:
        if _is_api_request():
            return jsonify({"error": "No file selected."}), 400
        return redirect(url_for("index", error="No file selected."))

    file = request.files["file"]

    if file.filename == "":
        if _is_api_request():
            return jsonify({"error": "No file selected."}), 400
        return redirect(url_for("index", error="No file selected."))

    if not _allowed_file(file.filename):
        if _is_api_request():
            return jsonify({"error": "Only PDF files are accepted."}), 415
        return redirect(url_for("index", error="Only PDF files are accepted."))

    # Session-scoped storage
    resume_id = _get_or_create_resume_id()
    upload_dir = os.path.join(app.config["UPLOAD_FOLDER"], resume_id)
    index_dir = os.path.join(VECTOR_INDEX_FOLDER, resume_id)

    # Clean previous upload for this session
    try:
        if os.path.isdir(upload_dir):
            shutil.rmtree(upload_dir)
    except Exception as e:
        logger.warning("Could not clean upload dir: %s", e)

    try:
        if os.path.isdir(index_dir):
            shutil.rmtree(index_dir)
    except Exception as e:
        logger.warning("Could not clean index dir: %s", e)

    # Invalidate cache
    _vector_cache.pop(resume_id, None)

    os.makedirs(upload_dir, exist_ok=True)
    os.makedirs(index_dir, exist_ok=True)

    filename = secure_filename(file.filename)
    file_path = os.path.join(upload_dir, filename)
    file.save(file_path)
    logger.info("Saved resume → %s", file_path)

    # Extract text
    resume_text = extract_text_from_pdf(file_path)
    if not resume_text or not resume_text.strip():
        if _is_api_request():
            return jsonify(
                {
                    "error": "Could not extract text from PDF. Is it a valid, non-scanned document?"
                }
            ), 422
        return redirect(
            url_for(
                "index",
                error="Could not extract text from PDF. Is it a valid, non-scanned document?",
            )
        )

    # Build vector index
    if text_splitter is None or FAISS is None:
        if _is_api_request():
            return jsonify({
                "error": "Vector search features are unavailable because required dependencies are not installed."
            }), 500
        return redirect(
            url_for(
                "index",
                error="Vector search features are unavailable because required dependencies are not installed.",
            )
        )

    chunks = text_splitter.split_text(resume_text)
    if not chunks:
        if _is_api_request():
            return jsonify({"error": "The resume did not produce any text chunks for indexing."}), 422
        return redirect(
            url_for(
                "index",
                error="The resume did not produce any text chunks for indexing.",
            )
        )

    vectorstore = FAISS.from_texts(chunks, get_embeddings())
    vectorstore.save_local(index_dir)
    _vector_cache[resume_id] = vectorstore
    logger.info("FAISS index built → %s (%d chunks)", index_dir, len(chunks))

    # Store filename in session for display
    session["resume_filename"] = filename

    # Run resume analysis via LLM
    resume_analysis = run_resume_analysis(resume_text)

    if _is_api_request():
        return jsonify(
            {
                "resume_analysis": resume_analysis,
                "filename": filename,
                "llm_provider": get_llm_provider_name() or "Unavailable (Check credentials)",
                "resume_id": resume_id,
            }
        )

    return render_template(
        "results.html",
        resume_analysis=resume_analysis,
        filename=filename,
        llm_provider=get_llm_provider_name() or "Unavailable (Check credentials)",
    )


@app.route("/api/upload", methods=["POST"])
def upload_file_api():
    return upload_file()


@app.route("/job", methods=["GET", "POST"])
def job_match():
    job_match_result = None
    job_description = ""
    if request.method == "POST":
        job_description = request.form.get("job_description", "").strip()
        if not job_description:
            if _is_api_request():
                return jsonify({"error": "Please provide a job description."}), 400
            return render_template("job.html", error="Please provide a job description.")

        resume_text = None
        if "resume_id" in session and "resume_filename" in session:
            resume_id = session["resume_id"]
            filename = session["resume_filename"]
            resume_file_path = os.path.join(app.config["UPLOAD_FOLDER"], resume_id, filename)
            if os.path.exists(resume_file_path):
                resume_text = extract_text_from_pdf(resume_file_path)

        job_match_result = run_job_match(job_description, resume_text)

        if _is_api_request():
            return jsonify(
                {
                    "job_description": job_description,
                    "job_match_result": job_match_result,
                }
            )

    return render_template(
        "job.html",
        job_match_result=job_match_result,
        job_description=job_description,
    )


@app.route("/ask", methods=["GET", "POST"])
def ask_query():
    if request.method == "POST":
        query = request.form.get("query", "").strip()
        if not query:
            if _is_ajax_request():
                return jsonify({"error": "Empty query"}), 400
            return render_template("ask.html", error="Please enter a question.")

        resume_id = _get_or_create_resume_id()
        result = perform_qa(query, resume_id)

        # Content negotiation: AJAX / fetch → JSON, browser form → HTML
        if _is_ajax_request():
            return jsonify({"query": query, "result": result})

        return render_template("qa_results.html", query=query, result=result)

    return render_template("ask.html")


@app.route("/company-research", methods=["GET", "POST"])
def company_research():
    report = None
    company_name = ""
    if request.method == "POST":
        company_name = request.form.get("company_name", "").strip()
        if company_name:
            report = generate_company_research_report(company_name)
    return render_template(
        "company_research.html",
        report=report,
        company_name=company_name,
    )


@app.route("/api/company-research", methods=["POST"])
def company_research_api():
    payload = request.get_json(silent=True) or {}
    company_name = payload.get("company_name", "").strip()
    if not company_name:
        return jsonify({"error": "company_name is required"}), 400
    report = generate_company_research_report(company_name)
    return jsonify({"company_name": company_name, "report": report})


@app.route("/interview-coach", methods=["GET", "POST"])
def interview_coach():
    interview_report = None
    interview_history = session.get("interview_history", [])
    interview_mode = session.get("interview_mode", "")
    questions = session.get("interview_questions", [])
    current_index = session.get("current_question_index", 0)
    awaiting_next = session.get("awaiting_next", False)
    interview_complete = session.get("interview_complete", False)
    final_report = session.get("interview_final_report")

    resume_file_present = (
        "resume_filename" in session
        and os.path.exists(
            os.path.join(app.config["UPLOAD_FOLDER"], session.get("resume_id", ""), session["resume_filename"])
        )
    )
    if questions and not resume_file_present:
        _reset_interview_session()
        interview_history = []
        questions = []
        current_index = 0
        awaiting_next = False
        interview_complete = False
        final_report = None
        current_question = None
    elif questions and 0 <= current_index < len(questions):
        current_question = questions[current_index]
    else:
        current_question = None

    if request.method == "POST":
        action = request.form.get("action", "start")

        if action == "start":
            resume_file = request.files.get("resume_file")
            mode = request.form.get("mode", "Mixed")
            resume_text = ""
            if resume_file and resume_file.filename:
                if _allowed_file(resume_file.filename):
                    resume_id = _get_or_create_resume_id()
                    upload_dir = os.path.join(app.config["UPLOAD_FOLDER"], resume_id)
                    os.makedirs(upload_dir, exist_ok=True)
                    filename = secure_filename(resume_file.filename)
                    file_path = os.path.join(upload_dir, filename)
                    resume_file.save(file_path)
                    resume_text = extract_text_from_pdf(file_path)
                    session["resume_filename"] = filename
                else:
                    interview_report = "⚠️ Only PDF resumes are supported for the interview coach."
            else:
                if "resume_id" in session and "resume_filename" in session:
                    resume_path = os.path.join(
                        app.config["UPLOAD_FOLDER"], session["resume_id"], session["resume_filename"]
                    )
                    if os.path.exists(resume_path):
                        resume_text = extract_text_from_pdf(resume_path)

            if resume_text:
                _reset_interview_session()
                question_list_text = generate_interview_questions(resume_text, mode)
                question_count = 10 if mode.strip().lower() == "technical" else 6
                questions = _parse_interview_questions(question_list_text, max_questions=question_count)
                if not questions:
                    questions = [question_list_text.strip()]
                session["interview_questions"] = questions
                session["interview_mode"] = mode
                session["current_question_index"] = 0
                session["interview_history"] = []
                session["awaiting_next"] = False
                session["interview_complete"] = False
                session["interview_final_report"] = None
                interview_history = []
                interview_mode = mode
                current_index = 0
                current_question = questions[0]
                interview_report = None
            elif interview_report is None:
                interview_report = "Please upload a resume or use the previously uploaded resume to start the interview coach."

        elif action == "answer":
            answer_text = request.form.get("answer_text", "").strip()
            if not questions or current_index is None or current_index >= len(questions):
                interview_report = "No active interview session found. Start a new interview to continue."
            elif not answer_text:
                interview_report = "Please type or transcribe your answer before submitting."
            else:
                question = questions[current_index]
                evaluation = evaluate_interview_answer_legacy(question, answer_text)
                parsed_evaluation = _parse_interview_evaluation(evaluation)
                interview_history.append(
                    {
                        "question": question,
                        "answer": answer_text,
                        "evaluation_data": parsed_evaluation,
                    }
                )
                session["interview_history"] = interview_history
                session["awaiting_next"] = True
                interview_report = None
                if current_index == len(questions) - 1:
                    session["interview_complete"] = True
                    session["awaiting_next"] = False
                    final_report = summarize_interview_report(interview_history, interview_mode)
                    session["interview_final_report"] = final_report

                awaiting_next = session["awaiting_next"]
                interview_complete = session["interview_complete"]

        elif action == "next":
            if questions and current_index < len(questions) - 1:
                current_index += 1
                session["current_question_index"] = current_index
                session["awaiting_next"] = False
                session["show_next"] = False
                current_question = questions[current_index]
                interview_report = None
            else:
                interview_report = "No further questions. Complete the interview to view your final report."

        elif action == "reset":
            _reset_interview_session()
            interview_history = []
            questions = []
            current_question = None
            interview_mode = ""
            current_index = 0
            awaiting_next = False
            interview_complete = False
            final_report = None
            interview_report = "Interview session has been reset. Upload a resume to start again."

    total_questions = len(questions)
    current_feedback = None
    final_report_data = None
    if interview_history:
        last_entry = interview_history[-1]
        current_feedback = last_entry.get("evaluation_data")
    if interview_complete and final_report:
        final_report_data = _parse_final_report_text(final_report)
    progress_percent = int(((current_index + 1) / total_questions) * 100) if total_questions else 0

    return render_template(
        "interview_coach.html",
        interview_report=interview_report,
        interview_history=interview_history,
        current_question=current_question,
        interview_mode=interview_mode,
        current_index=current_index,
        total_questions=total_questions,
        awaiting_next=awaiting_next,
        interview_complete=interview_complete,
        final_report=final_report,
        final_report_data=final_report_data,
        current_feedback=current_feedback,
        progress_percent=progress_percent,
    )


def _is_ajax_request() -> bool:
    """Detect whether the incoming request is from fetch / XMLHttpRequest."""
    if request.headers.get("X-Requested-With") == "XMLHttpRequest":
        return True
    if "application/json" in request.headers.get("Accept", ""):
        return True
    if request.headers.get("Sec-Fetch-Mode") == "cors":
        return True
    return False


def _is_api_request() -> bool:
    """Detect whether the current request expects a JSON response."""
    return request.is_json or _is_ajax_request()


job_match_template = """\
Role: You are an AI career intelligence engine.

Task: Based on the job description below, produce a structured job-fit analysis, resume keyword guidance, a tailored sample resume outline, and a match strength summary.

Requirements:
- Summarize the role, team focus, and core responsibilities.
- Identify the top 8-10 keywords and phrases that should be included in the resume.
- Provide a sample resume outline or tailored bullet list for this role.
- Give a match strength score from 0-100, explaining how strongly the candidate fits the job.
- Highlight the candidate's strongest alignment and any gaps if a resume is available.
- Provide practical resume suggestions to improve fit for this position.

Job Description:
{job_description}

Candidate Resume Text:
{resume_text}
"""

job_prompt = PromptTemplate(
    input_variables=["job_description", "resume_text"],
    template=job_match_template,
)


def run_job_match(job_description: str, resume_text: str | None = None) -> str:
    llm = get_llm()
    if llm is None:
        return (
            "⚠️ No LLM API key configured. Please set `GROQ_API_KEY`, `GEMINI_API_KEY`, or `OPENAI_API_KEY` in a `.env` file and restart the server."
        )

    resume_text = resume_text or "No resume uploaded for this session."
    chain = job_prompt | llm
    result = chain.invoke(
        {"job_description": job_description, "resume_text": resume_text}
    )
    if hasattr(result, 'content'):
        return result.content
    return str(result)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    logger.info("Starting AI Resume Coach server …")
    provider = get_llm_provider_name()
    if provider:
        logger.info("Active LLM provider: %s", provider)
    else:
        logger.warning(
            "⚠️  No LLM API key found. Set GROQ_API_KEY or GEMINI_API_KEY in a .env file."
        )
    app.run(debug=True)
