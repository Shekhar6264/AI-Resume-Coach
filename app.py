import os
import re
import json
import uuid
import shutil
import logging
import urllib.parse
import urllib.request
import urllib.error

from flask import Flask, request, render_template, redirect, url_for, session, jsonify
from werkzeug.utils import secure_filename
from dotenv import load_dotenv
from auth_service import auth_bp, current_user, load_role_plan, login_required, save_role_plan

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
# Skill Gap Analysis (per PDF design: levels 0-4, importance weighting, priority)
# ---------------------------------------------------------------------------

# Estimated skill level of student: 0=no evidence, 1=evidence in one project/course,
# 2=evidence in several projects, 3=evidence with practice, 4=mastery
STUDENT_LEVEL_DESC = {
    0: "No evidence of skill presence",
    1: "Evidence in one coursework/project",
    2: "Evidence in several projects",
    3: "Evidence with practice/experience",
    4: "Mastery / extensive experience",
}

# Expected skill level from job description: 1-4
EXPECTED_LEVEL_DESC = {
    1: "Basic familiarity",
    2: "Working proficiency",
    3: "Strong proficiency",
    4: "Expert level",
}

# Skill importance weights from job description (normalized)
# These are placeholder; in production, these would come from job analysis
DEFAULT_SKILL_WEIGHTS = {
    "python": 1.0,
    "java": 1.0,
    "javascript": 1.0,
    "typescript": 1.0,
    "react": 0.9,
    "aws": 0.8,
    "docker": 0.8,
    "kubernetes": 0.7,
    "sql": 1.0,
    "git": 0.6,
}


def assess_skill_level(resume_text: str, skill: str) -> int:
    """
    Estimate the student's skill level (0-4) based on evidence in resume.
    Level 0: No evidence. Level 1: One project/course. Level 2: Several projects.
    Level 3: Evidence with practice. Level 4: Mastery.
    """
    if not resume_text or not skill:
        return 0

    lower_text = resume_text.lower()
    skill_pattern = skill.lower()

    # Count occurrences/projects evidence
    # Simple heuristic: count how many times the skill appears with context
    import re

    # Find mentions with context - look for skill in project descriptions, coursework, etc.
    mentions = re.findall(rf'\b{re.escape(skill_pattern)}\b', lower_text)
    mention_count = len(mentions)

    # Also check for related terms/context
    # If skill appears in multiple project descriptions, that's stronger evidence
    project_keywords = ["project", "internship", "experience", "work", "developed", "built", "created"]
    project_context_count = 0
    for kw in project_keywords:
        # Build pattern: keyword followed by skill OR skill followed by keyword
        escaped_kw = re.escape(kw)
        escaped_skill = re.escape(skill_pattern)
        pattern = rf"\b{escaped_kw}\b.*\b{escaped_skill}\b|\b{escaped_skill}\b.*\b{escaped_kw}\b"
        project_context_count += len(re.findall(pattern, lower_text))

    # Heuristic for level assignment
    if mention_count == 0:
        return 0  # No evidence
    elif mention_count <= 2 and project_context_count <= 1:
        return 1  # Evidence in one project/course
    elif mention_count <= 5 and project_context_count <= 3:
        return 2  # Evidence in several projects
    elif mention_count > 5 or project_context_count > 3:
        return 3  # Evidence with practice
    else:
        return 4  # Mastery (extensive evidence)


def calculate_skill_gap(student_level: int, expected_level: int) -> int:
    """Calculate skill gap: g = max(0, expected - student)"""
    return max(0, expected_level - student_level)


def calculate_priority(gap: int, importance_weight: float) -> float:
    """Calculate priority: p = a * g / 4"""
    return (importance_weight * gap) / 4.0


def analyze_skill_gaps(resume_text: str, job_requirements: dict) -> dict:
    """
    Full skill gap analysis per PDF Section E design.
    Returns gaps with levels, gaps, priorities, and recommendations.
    """
    if not resume_text:
        return {"error": "No resume text available"}

    gaps = []
    all_skills = set(DEFAULT_SKILL_WEIGHTS.keys())

    # Check each skill
    for skill in all_skills:
        student_level = assess_skill_level(resume_text, skill)
        # Expected level: default to 2 (working proficiency) if not specified
        expected_level = job_requirements.get(skill, 2) if isinstance(job_requirements, dict) else 2
        gap = calculate_skill_gap(student_level, expected_level)
        priority = calculate_priority(gap, DEFAULT_SKILL_WEIGHTS.get(skill, 1.0))

        gaps.append({
            "skill": skill,
            "student_level": student_level,
            "student_level_desc": STUDENT_LEVEL_DESC.get(student_level, "Unknown"),
            "expected_level": expected_level,
            "expected_level_desc": EXPECTED_LEVEL_DESC.get(expected_level, "Unknown"),
            "gap": gap,
            "priority": round(priority, 2),
        })

    # Sort by priority (highest first)
    gaps.sort(key=lambda x: x["priority"], reverse=True)

    # Calculate overall metrics
    total_gaps = sum(1 for g in gaps if g["gap"] > 0)
    avg_priority = sum(g["priority"] for g in gaps) / len(gaps) if gaps else 0

    return {
        "gaps": gaps,
        "total_skills_checked": len(gaps),
        "skills_with_gaps": total_gaps,
        "average_priority": round(avg_priority, 2),
        "resume_text_analyzed": len(resume_text),
    }


# ---------------------------------------------------------------------------
# DSA Practice Resources (for skill gap remediation)
# ---------------------------------------------------------------------------

DSA_TOPICS = {
    "binary search": {
        "description": "Search a sorted array by repeatedly dividing the search interval",
        "leetcode_problems": [
            {"id": "704", "title": "Binary Search", "difficulty": "Easy", "url": "https://leetcode.com/problems/binary-search/"},
            {"id": "35", "title": "Search Insert Position", "difficulty": "Easy", "url": "https://leetcode.com/problems/search-insert-position/"},
            {"id": "153", "title": "Find in Mountain Array", "difficulty": "Medium", "url": "https://leetcode.com/problems/find-in-mountain-array/"},
            {"id": "33", "title": "Search in Rotated Sorted Array", "difficulty": "Medium", "url": "https://leetcode.com/problems/search-in-rotated-sorted-array/"},
        ],
        "gfg_problems": [
            {"id": "", "title": "Binary Search", "difficulty": "Easy", "url": "https://www.geeksforgeeks.org/binary-search/"},
        ],
        "concepts": ["sorted array", "divide and conquer", "time complexity O(log n)"]
    },
    "binary tree": {
        "description": "Tree data structure where each node has at most 2 children",
        "leetcode_problems": [
            {"id": "100", "title": "Same Tree", "difficulty": "Easy", "url": "https://leetcode.com/problems/same-tree/"},
            {"id": "101", "title": "Symmetric Tree", "difficulty": "Easy", "url": "https://leetcode.com/problems/symmetric-tree/"},
        ],
        "gfg_problems": [
            {"id": "", "title": "Binary Tree Traversal", "difficulty": "Easy", "url": "https://www.geeksforgeeks.org/binary-tree-traversal/"},
        ],
    },
    "linked list": {
        "description": "Linear data structure elements stored in separate memory locations",
        "leetcode_problems": [
            {"id": "206", "title": "Reverse Linked List", "difficulty": "Easy", "url": "https://leetcode.com/problems/reverse-linked-list/"},
            {"id": "21", "title": "Merge Two Sorted Lists", "difficulty": "Easy", "url": "https://leetcode.com/problems/merge-two-sorted-lists/"},
        ],
        "gfg_problems": [
            {"id": "", "title": "Linked List Deletion", "difficulty": "Easy", "url": "https://www.geeksforgeeks.org/deletion-in-linked-list/"},
        ],
    },
    "sorting": {
        "description": "Arrange elements in a specific order (ascending/descending)",
        "leetcode_problems": [
            {"id": "912", "title": "Sort an Array", "difficulty": "Medium", "url": "https://leetcode.com/problems/sort-an-array/"},
        ],
        "gfg_problems": [
            {"id": "", "title": "Sorting Algorithms", "difficulty": "Medium", "url": "https://www.geeksforgeeks.org/sorting-algorithms/"},
        ],
    },
    "dynamic programming": {
        "description": "Solve problems by breaking them into overlapping subproblems",
        "leetcode_problems": [
            {"id": "70", "title": "Climbing Stairs", "difficulty": "Easy", "url": "https://leetcode.com/problems/climbing-stairs/"},
            {"id": "70", "title": "Coin Change", "difficulty": "Medium", "url": "https://leetcode.com/problems/coin-change/"},
        ],
        "gfg_problems": [
            {"id": "", "title": "Dynamic Programming Introduction", "difficulty": "Easy", "url": "https://www.geeksforgeeks.org/dynamic-programming/"},
        ],
    }
}


def get_dsa_resources(weak_topics: list) -> dict:
    """
    Get practice resources for weak DSA topics.
    Returns LeetCode and GeeksforGeeks links organized by topic.
    """
    resources = {}

    for topic in weak_topics:
        topic_lower = topic.lower().strip()
        if topic_lower in DSA_TOPICS:
            resources[topic] = DSA_TOPICS[topic_lower]
        else:
            # Try partial match
            found = False
            for key, value in DSA_TOPICS.items():
                if topic_lower in key.lower() or key.lower() in topic_lower:
                    resources[topic] = value
                    found = True
                    break
            if not found:
                # Return generic resources
                resources[topic] = {
                    "description": f"Practice resources for {topic}",
                    "leetcode_problems": [
                        {"id": "", "title": f"{topic} practice", "difficulty": "Medium", "url": f"https://leetcode.com/problems/{topic.replace(' ', '-').lower()}/"}
                    ],
                    "gfg_problems": [{"id": "", "title": f"{topic} practice", "difficulty": "Medium", "url": f"https://www.geeksforgeeks.org/{topic.replace(' ', '-').lower()}/"}]
                }

    return resources


def format_practice_questions(resources: dict) -> str:
    """
    Format practice questions as HTML with clickable links.
    """
    if not resources:
        return "<p>No specific DSA topics identified as weak. Focus on general algorithmic practice.</p>"

    html_parts = []

    for topic, topic_resources in resources.items():
        html_parts.append(f'''
        <div class="glass-panel rounded-xl p-4 mb-4 border-brand-500/20 border-transition">
            <h5 class="text-white font-bold text-sm uppercase tracking-wider mb-3">
                <i class="fa-solid fa-brain text-brand-400 mr-2"></i>{topic.capitalize()}
            </h5>
            <p class="text-[10px] text-dark-400 mb-3">{topic_resources.get('description', '')}</p>

            <div class="grid grid-cols-2 gap-2">
                <!-- LeetCode Links -->
                <div>
                    <p class="text-[10px] text-dark-400 uppercase tracking-wider text-brand-300 mb-2">LeetCode Practice</p>
                    <ul class="space-y-1>
''')
        # Add LeetCode problems
        leetcode_problems = topic_resources.get('leetcode_problems', [])
        if leetcode_problems:
            for problem in leetcode_problems:
                html_parts.append(f'''
                            <li>
                                <a href="{problem.get('url', '#')}"
                                   target="_blank"
                                   class="text-sm text-brand-400 hover:text-brand-300 transition-colors flex items-center space-x-2 rounded px-2 py-1 group">
                                    <i class="fa-solid fa-link text-[9px]"></i>
                                    <span>{problem.get('title', 'Problem')}</span>
                                    <span class="text-[8px] bg-brand-500/20 text-brand-400 px-1 py-0.5 rounded ml-auto">{problem.get('difficulty', '')}</span>
                                </a>
                            </li>
                        ''')

        html_parts.append('''</ul>
                </div>

                <!-- GFG Links -->
                <div>
                    <p class="text-[10px] text-dark-400 uppercase tracking-wider text-emerald-400 mb-2">GeeksforGeeks</p>
                    <ul class="space-y-1>
''')
        # Add GFG problems
        gfg_problems = topic_resources.get('gfg_problems', [])
        if gfg_problems:
            for problem in gfg_problems:
                html_parts.append(f'''
                            <li>
                                <a href="{problem.get('url', '#')}"
                                   target="_blank"
                                   class="text-sm text-emerald-400 hover:text-emerald-300 transition-colors flex items-center space-x-2 rounded px-2 py-1 group">
                                    <i class="fa-solid fa-code text-[9px]"></i>
                                    <span>{problem.get('title', 'Article')}</span>
                                </a>
                            </li>
                        ''')

        html_parts.append('''</ul>
                </div>
            </div>
        </div>
        ''')

    return "\n".join(html_parts) if html_parts else "<p>No resources available for the identified topics.</p>"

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
app.jinja_env.add_extension("jinja2.ext.do")
app.secret_key = os.getenv("FLASK_SECRET_KEY", os.urandom(32).hex())

UPLOAD_FOLDER = "uploads"
VECTOR_INDEX_FOLDER = "vector_index"
ALLOWED_EXTENSIONS = {".pdf"}
MAX_CONTENT_LENGTH = 10 * 1024 * 1024  # 10 MB

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH
app.register_blueprint(auth_bp)


@app.before_request
def protect_workspace_apis():
    """Require a signed-in account for React workspace data and AI actions."""
    path = request.path
    if not (path.startswith("/api/") or path in {"/job", "/ask"}):
        return None
    if path.startswith("/api/auth/"):
        return None
    user = current_user()
    if user and session.get("auth_email") and session.get("auth_email") != user["email"]:
        session.clear()
        return jsonify({"error": "This browser session belongs to another account. Please sign in again."}), 401
    if user:
        session.setdefault("auth_email", user["email"])
        return None
    return jsonify({"error": "Please sign in to continue."}), 401

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(VECTOR_INDEX_FOLDER, exist_ok=True)

# ---------------------------------------------------------------------------
# LLM Initialisation (supports Groq and Gemini)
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
            model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
            temperature=0,
            api_key=groq_key,
        )
        _llm_provider = f"Groq ({os.getenv('GROQ_MODEL', 'openai/gpt-oss-120b')})"

    elif gemini_key:
        from langchain_google_genai import ChatGoogleGenerativeAI

        _llm_instance = ChatGoogleGenerativeAI(
            model=os.getenv("GEMINI_MODEL", "gemini-3.8-flash"),
            temperature=0,
            google_api_key=gemini_key,
        )
        _llm_provider = f"Google Gemini ({os.getenv('GEMINI_MODEL', 'gemini-3.8-flash')})"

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


def _large_question_bank_distribution(mode: str = "Mixed") -> dict:
    mode_key = (mode or "Mixed").strip().lower()
    if mode_key == "technical":
        return {"technical": 30}
    elif mode_key == "project":
        return {"project": 30}
    elif mode_key == "resume":
        return {"resume": 30}
    elif mode_key == "hr":
        return {"hr": 30}
    elif mode_key in ("system design", "system_design"):
        return {"system_design": 30}
    elif mode_key == "behavioral":
        return {"behavioral": 30}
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
    if mode_key == "technical":
        return {"technical": question_count}
    elif mode_key == "project":
        return {"project": question_count}
    elif mode_key == "resume":
        return {"resume": question_count}
    elif mode_key == "hr":
        return {"hr": question_count}
    elif mode_key in ("system design", "system_design"):
        return {"system_design": question_count}
    elif mode_key == "behavioral":
        return {"behavioral": question_count}

    presets = {
        "mixed": {"resume": 2, "project": 2, "technical": 2, "behavioral": 2, "hr": 1, "system_design": 1},
    }
    base = presets["mixed"].copy()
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
            question_count=sum(_large_question_bank_distribution(config.mode).values()),
            distribution=_large_question_bank_distribution(config.mode),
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
        data = request.get_json(silent=True) or request.form or {}
        skip_follow_up = data.get("skip_follow_up", False) or data.get("action") == "skip"

        session_data = session.get("interview_session_state")
        if not session_data:
            return jsonify({"error": "No active interview session"}), 400
        
        session_state = InterviewSessionState.from_dict(session_data)

        if skip_follow_up:
            session_state.follow_up_queue = []
        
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

        # Add skill gap analysis to final report
        resume_text = session_state.resume_text if hasattr(session_state, 'resume_text') else ""
        skill_gap_analysis = {}
        if resume_text:
            job_requirements = session_state.config.to_dict().get("job_requirements", {}) if hasattr(session_state.config, 'to_dict') else {}
            if not job_requirements and "job_requirements" in session:
                job_requirements = session.get("job_requirements", {})
            skill_gap_analysis = analyze_skill_gaps(resume_text, job_requirements)

        return jsonify({
            "success": True,
            "final_report": session_state.final_report,
            "interview_history": session_state.interview_history,
            "config": session_state.config.to_dict(),
            "skill_gap_analysis": skill_gap_analysis
        })

    except Exception as e:
        logger.error(f"Interview report error: {e}")
        return jsonify({"error": str(e)}), 500


@app.route("/api/interview-coach/config-options", methods=["GET"])
def interview_coach_config_options():
    """Get available configuration options for the interview coach."""
    user = current_user()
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
    try:
        resume_analysis = run_resume_analysis(resume_text)
    except Exception:
        logger.exception("Resume analysis provider failed")
        message = (
            "Resume text was extracted, but AI analysis is currently unavailable. "
            "Check the configured LLM model and API access, then try again."
        )
        if _is_api_request():
            return jsonify({"error": message, "resume_id": resume_id}), 502
        return render_template("index.html", error=message), 502

    # Add skill gap analysis (job requirements from form)
    job_requirements = request.form.get("job_requirements", "")
    skill_gap_analysis = {}
    if job_requirements:
        try:
            job_reqs = json.loads(job_requirements) if job_requirements.startswith("{") else {}
            skill_gap_analysis = analyze_skill_gaps(resume_text, job_reqs)
        except (json.JSONDecodeError, Exception) as e:
            logger.warning(f"Skill gap analysis error: {e}")

    # Add skill gap analysis
    job_requirements = request.form.get("job_requirements", "")
    skill_gap_analysis = {}
    if job_requirements:
        try:
            job_reqs = json.loads(job_requirements) if job_requirements.startswith("{") else {}
            skill_gap_analysis = analyze_skill_gaps(resume_text, job_reqs)
        except (json.JSONDecodeError, Exception) as e:
            logger.warning(f"Skill gap analysis error: {e}")

    try:
        with open(os.path.join(upload_dir, "analysis.json"), "w", encoding="utf-8") as analysis_file:
            json.dump({"resume_analysis": resume_analysis, "skill_gap_analysis": skill_gap_analysis}, analysis_file)
    except OSError:
        logger.exception("Could not persist resume analysis for the current session")

    if _is_api_request():
        return jsonify(
            {
                "resume_analysis": resume_analysis,
                "filename": filename,
                "llm_provider": get_llm_provider_name() or "Unavailable (Check credentials)",
                "resume_id": resume_id,
                "skill_gap_analysis": skill_gap_analysis,
            }
        )

    return render_template(
        "results.html",
        resume_analysis=resume_analysis,
        filename=filename,
        llm_provider=get_llm_provider_name() or "Unavailable (Check credentials)",
        skill_gap_analysis=skill_gap_analysis,
    )


@app.route("/api/upload", methods=["POST"])
def upload_file_api():
    return upload_file()


@app.route("/api/session", methods=["GET"])
def session_state_api():
    """Return the current browser session's resumable UI state without resume text."""
    resume_id = session.get("resume_id")
    filename = session.get("resume_filename")
    resume_path = (
        os.path.join(app.config["UPLOAD_FOLDER"], resume_id, filename)
        if resume_id and filename else None
    )
    interview = session.get("interview_session_state") or {}
    selected = interview.get("selected_questions", [])
    index = interview.get("current_question_index", 0)
    current_question = None
    followups = interview.get("follow_up_queue", [])
    if followups:
        current_question = followups[0]
    elif index < len(selected):
        current_question = selected[index]

    saved_analysis = {}
    if resume_id:
        analysis_path = os.path.join(app.config["UPLOAD_FOLDER"], resume_id, "analysis.json")
        try:
            with open(analysis_path, "r", encoding="utf-8") as analysis_file:
                saved_analysis = json.load(analysis_file)
        except (OSError, json.JSONDecodeError):
            saved_analysis = {}

    user = current_user()
    return jsonify({
        "resume": {
            "uploaded": bool(resume_path and os.path.exists(resume_path)),
            "filename": filename if resume_path and os.path.exists(resume_path) else None,
            "analysis": saved_analysis.get("resume_analysis"),
            "skill_gap_analysis": saved_analysis.get("skill_gap_analysis", {}),
        },
        "interview": {
            "active": bool(interview),
            "complete": bool(interview.get("interview_complete", False)),
            "config": interview.get("config"),
            "current_question": current_question,
            "current_index": index,
            "total_questions": len(selected),
            "history": interview.get("interview_history", []),
            "adaptive_state": interview.get("adaptive_state", {}),
            "final_report": interview.get("final_report"),
        },
        "role_plan": load_role_plan(user["email"]),
    })


ROLE_SKILLS = {
    "python": {"aliases": ["python"], "category": "language"},
    "java": {"aliases": ["java"], "category": "language"},
    "javascript": {"aliases": ["javascript", "js"], "category": "language"},
    "typescript": {"aliases": ["typescript", "ts"], "category": "language"},
    "react": {"aliases": ["react", "react.js", "reactjs"], "category": "framework"},
    "sql": {"aliases": ["sql", "structured query language"], "category": "database"},
    "dsa": {"aliases": ["data structures", "algorithms", "dsa"], "category": "dsa"},
    "arrays": {"aliases": ["array", "arrays"], "category": "dsa"},
    "binary search": {"aliases": ["binary search"], "category": "dsa"},
    "linked lists": {"aliases": ["linked list", "linked lists"], "category": "dsa"},
    "trees": {"aliases": ["binary tree", "trees", "tree traversal"], "category": "dsa"},
    "graphs": {"aliases": ["graph", "graphs", "graph traversal"], "category": "dsa"},
    "dynamic programming": {"aliases": ["dynamic programming", "dp"], "category": "dsa"},
    "sorting": {"aliases": ["sorting", "sort algorithms"], "category": "dsa"},
    "operating systems": {"aliases": ["operating system", "operating systems", "os", "process scheduling", "deadlock"], "category": "theory"},
    "dbms": {"aliases": ["dbms", "database management", "normalization", "transactions"], "category": "theory"},
    "computer networks": {"aliases": ["computer network", "computer networks", "networking", "tcp/ip", "osi model"], "category": "theory"},
    "oop": {"aliases": ["object oriented", "object-oriented", "oop", "design patterns"], "category": "theory"},
    "aptitude": {"aliases": ["aptitude", "quantitative reasoning", "logical reasoning"], "category": "aptitude"},
    "aws": {"aliases": ["aws", "amazon web services"], "category": "cloud"},
    "docker": {"aliases": ["docker", "containers"], "category": "cloud"},
    "kubernetes": {"aliases": ["kubernetes", "k8s"], "category": "cloud"},
    "communication": {"aliases": ["communication", "presentation", "stakeholder"], "category": "professional"},
    "machine learning": {"aliases": ["machine learning", "ml", "model training"], "category": "data"},
    "statistics": {"aliases": ["statistics", "statistical", "probability"], "category": "data"},
}

ROLE_BASELINES = {
    "software": ["dsa", "sql", "operating systems", "dbms", "computer networks", "oop", "aptitude", "communication"],
    "backend": ["dsa", "python", "java", "sql", "dbms", "operating systems", "computer networks", "oop", "aptitude", "communication"],
    "frontend": ["dsa", "javascript", "typescript", "react", "sql", "oop", "aptitude", "communication"],
    "data": ["python", "sql", "statistics", "machine learning", "dsa", "aptitude", "communication"],
    "devops": ["python", "aws", "docker", "kubernetes", "operating systems", "computer networks", "sql", "aptitude", "communication"],
}


def _role_baseline(role_title):
    role = role_title.lower()
    if any(token in role for token in ("frontend", "front-end", "ui engineer", "react")):
        return ROLE_BASELINES["frontend"]
    if any(token in role for token in ("backend", "back-end", "api engineer")):
        return ROLE_BASELINES["backend"]
    if any(token in role for token in ("data scientist", "machine learning", "ml engineer", "data analyst")):
        return ROLE_BASELINES["data"]
    if any(token in role for token in ("devops", "cloud engineer", "platform engineer", "site reliability")):
        return ROLE_BASELINES["devops"]
    if any(token in role for token in ("software", "developer", "engineer", "sde", "intern")):
        return ROLE_BASELINES["software"]
    return []


@app.route("/api/role-plan", methods=["POST"])
@login_required
def create_role_plan_api():
    """Compare resume evidence with the selected role and build ranked learning tasks."""
    data = request.get_json(silent=True) or {}
    role_title = str(data.get("role_title", "")).strip()[:120]
    job_description = str(data.get("job_description", "")).strip()[:20000]
    if not role_title:
        return jsonify({"error": "Choose a target role to build its preparation plan."}), 400
    resume_id = session.get("resume_id")
    filename = session.get("resume_filename")
    resume_path = os.path.join(app.config["UPLOAD_FOLDER"], resume_id or "", filename or "")
    resume_text = extract_text_from_pdf(resume_path) if os.path.isfile(resume_path) else ""
    if not resume_text:
        return jsonify({"error": "Upload a text-based PDF resume before creating a role-specific plan."}), 400

    role_text = f"{role_title}\n{job_description}".lower()
    required = _role_baseline(role_title)
    detected = []
    for skill, info in ROLE_SKILLS.items():
        if any(re.search(rf"(?<![\w]){re.escape(alias)}(?![\w])", role_text) for alias in info["aliases"]):
            detected.append(skill)
    # Explicit role description skills take precedence, while role baselines fill in core expectations.
    selected = list(dict.fromkeys(detected + required))
    if not selected:
        selected = ["dsa", "sql", "operating systems", "dbms", "computer networks", "oop", "aptitude"]

    matched = []
    for skill in selected:
        aliases = ROLE_SKILLS[skill]["aliases"]
        evidence_level = max(assess_skill_level(resume_text, alias) for alias in aliases)
        expected_level = 3 if skill in detected else 2
        weight = 1.2 if skill in detected else 0.8
        gap = calculate_skill_gap(evidence_level, expected_level)
        matched.append({
            "skill": skill,
            "category": ROLE_SKILLS[skill]["category"],
            "student_level": evidence_level,
            "student_level_desc": STUDENT_LEVEL_DESC[evidence_level],
            "expected_level": expected_level,
            "expected_level_desc": EXPECTED_LEVEL_DESC[expected_level],
            "gap": gap,
            "required_by_role": skill in detected,
            "priority": round(calculate_priority(gap, weight), 2),
        })
    matched.sort(key=lambda item: (item["priority"], item["gap"]), reverse=True)
    weak_skills = [skill for skill in matched if skill["gap"] > 0]
    learning_topics = list(weak_skills)
    # Expand a broad DSA gap into a concrete practice sequence with problem-level resources.
    dsa_gap = next((skill for skill in weak_skills if skill["skill"] == "dsa"), None)
    if dsa_gap:
        for topic in ("arrays", "binary search", "linked lists", "trees", "graphs", "dynamic programming"):
            if not any(item["skill"] == topic for item in learning_topics):
                learning_topics.append({
                    **dsa_gap, "skill": topic, "category": "dsa",
                    "required_by_role": False, "learning_sequence": True,
                })
    plan = {
        "role_title": role_title,
        "skills": matched,
        "weak_skills": weak_skills,
        "learning_topics": learning_topics,
        "skills_checked": len(matched),
        "skills_with_gaps": sum(skill["gap"] > 0 for skill in matched),
        "assessment_note": "Skill levels are resume evidence estimates, not a measure of employability. Edit your profile or practice history as you build evidence.",
    }
    save_role_plan(current_user()["email"], plan)
    return jsonify(plan)


PREFERRED_YOUTUBE_CHANNELS = [
    "take u forward", "tuf", "neso academy", "tutorials point", "apna college",
    "geeksforgeeks", "geeks for geeks", "sudhakar atchala",
]


@app.route("/api/youtube", methods=["GET"])
@login_required
def youtube_lessons_api():
    """Search YouTube Data API without exposing its API key to the browser."""
    topic = request.args.get("topic", "computer science interview preparation").strip()[:120]
    fallback = [{
        "channel": channel.title(),
        "url": "https://www.youtube.com/results?search_query=" + urllib.parse.quote_plus(f"{topic} {channel}"),
    } for channel in PREFERRED_YOUTUBE_CHANNELS]
    api_key = os.getenv("YOUTUBE_API_KEY")
    if not api_key:
        return jsonify({"configured": False, "videos": [], "channel_searches": fallback})
    params = urllib.parse.urlencode({
        "part": "snippet", "type": "video", "maxResults": 20,
        "q": topic, "key": api_key,
    })
    url = "https://www.googleapis.com/youtube/v3/search?" + params
    try:
        with urllib.request.urlopen(url, timeout=8) as response:
            payload = json.loads(response.read().decode("utf-8"))
        videos = []
        for item in payload.get("items", []):
            snippet = item.get("snippet", {})
            video_id = item.get("id", {}).get("videoId")
            if not video_id:
                continue
            channel = snippet.get("channelTitle", "")
            channel_norm = re.sub(r"[^a-z0-9]+", "", channel.lower())
            rank = next((idx for idx, preferred in enumerate(PREFERRED_YOUTUBE_CHANNELS)
                         if re.sub(r"[^a-z0-9]+", "", preferred) in channel_norm
                         or channel_norm in re.sub(r"[^a-z0-9]+", "", preferred)), None)
            videos.append({
                "title": snippet.get("title", "Video lesson"),
                "channel": channel,
                "video_id": video_id,
                "url": f"https://www.youtube.com/watch?v={video_id}",
                "thumbnail": snippet.get("thumbnails", {}).get("medium", {}).get("url"),
                "preferred": rank is not None,
                "rank": rank if rank is not None else len(PREFERRED_YOUTUBE_CHANNELS),
            })
        videos.sort(key=lambda item: item["rank"])
        for item in videos:
            item.pop("rank", None)
        return jsonify({"configured": True, "videos": videos[:12], "channel_searches": fallback})
    except (urllib.error.URLError, TimeoutError, ValueError, KeyError) as exc:
        logger.warning("YouTube search failed: %s", exc)
        return jsonify({"configured": True, "videos": [], "channel_searches": fallback})


@app.route("/api/reanalyze", methods=["POST"])
def reanalyze_saved_resume_api():
    """Retry AI analysis for the current session's already uploaded PDF."""
    resume_id = session.get("resume_id")
    filename = session.get("resume_filename")
    if not resume_id or not filename:
        return jsonify({"error": "Upload a resume before retrying analysis."}), 400

    upload_dir = os.path.join(app.config["UPLOAD_FOLDER"], resume_id)
    resume_path = os.path.join(upload_dir, filename)
    if not os.path.isfile(resume_path):
        return jsonify({"error": "The saved resume could not be found. Please upload it again."}), 404

    resume_text = extract_text_from_pdf(resume_path)
    if not resume_text:
        return jsonify({"error": "Could not extract text from the saved PDF. Please upload a text-based PDF."}), 422

    try:
        resume_analysis = run_resume_analysis(resume_text)
    except Exception:
        logger.exception("Resume re-analysis provider failed")
        return jsonify({"error": "AI analysis is unavailable right now. Check the configured model and try again."}), 502

    skill_gap_analysis = analyze_skill_gaps(resume_text, {})
    try:
        with open(os.path.join(upload_dir, "analysis.json"), "w", encoding="utf-8") as analysis_file:
            json.dump({"resume_analysis": resume_analysis, "skill_gap_analysis": skill_gap_analysis}, analysis_file)
    except OSError:
        logger.exception("Could not save retried resume analysis")
        return jsonify({"error": "Analysis completed, but could not be saved. Check workspace disk permissions."}), 500

    return jsonify({
        "resume_analysis": resume_analysis,
        "filename": filename,
        "llm_provider": get_llm_provider_name() or "Unavailable (Check credentials)",
        "resume_id": resume_id,
        "skill_gap_analysis": skill_gap_analysis,
    })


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
Role: You are an AI career intelligence engine and resume evaluator.

Task: Based on the job description and candidate resume below, produce a factual job-fit analysis.

STRICT FACTUAL GROUNDING & ANTI-HALLUCINATION RULES:
1. Base all matching, candidate match score, skills evaluation, alignment, and gaps STRICTLY AND ONLY on the explicit facts provided in Candidate Resume Text.
2. DO NOT invent, assume, or hallucinate candidate skills, past job titles, years of experience, or achievements that are not explicitly written in Candidate Resume Text.
3. If no resume text is available (e.g. Candidate Resume Text states no resume uploaded), state clearly at the very top:
"⚠️ No candidate resume uploaded for this session. Upload your resume on the Home page to get a personalized candidate match score, skill alignment, and gap analysis against this job description."
4. List exact matching keywords vs missing keywords between the Job Description and Candidate Resume Text.

Requirements:
- Summarize the role, team focus, and core responsibilities.
- Identify top 8-10 essential keywords required by the job.
- Evaluate match strength (0-100 score), strictly based on explicit resume overlap.
- Highlight strongest alignment and explicit missing gaps.
- Provide actionable resume tailoring recommendations.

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
