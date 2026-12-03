import os
import logging
import uuid
import json
import random
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field, asdict
from langchain_core.prompts import PromptTemplate

logger = logging.getLogger(__name__)

# =============================================================================
# DATA STRUCTURES
# =============================================================================

@dataclass
class Question:
    """Represents a single interview question with metadata."""
    id: str
    text: str
    category: str  # technical, project, resume, behavioral, hr, system_design
    difficulty: str  # easy, medium, hard
    tags: List[str] = field(default_factory=list)
    company_relevance: List[str] = field(default_factory=list)
    is_follow_up: bool = False
    parent_question_id: Optional[str] = None
    follow_up_type: Optional[str] = None  # deep_dive, clarification, alternative, scaling

    def to_dict(self) -> Dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict) -> 'Question':
        return cls(**data)


@dataclass
class InterviewConfig:
    """Configuration for an interview session."""
    mode: str = "Mixed"  # HR, Technical, Project, Resume, System Design, Mixed
    personality: str = "Standard"  # Friendly, Standard, Strict, FAANG, Startup
    difficulty: str = "Mixed"  # Easy, Medium, Hard, Mixed
    company: str = "Generic"  # Google, Amazon, Microsoft, Meta, EA, Uber, Flipkart, Oracle, Salesforce, Generic
    question_count: int = 10
    distribution: Dict[str, int] = field(default_factory=lambda: {
        "resume": 2,
        "project": 3,
        "technical": 2,
        "behavioral": 1,
        "hr": 1,
        "follow_up": 1
    })
    session_seed: str = field(default_factory=lambda: uuid.uuid4().hex[:8])

    def to_dict(self) -> Dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict) -> 'InterviewConfig':
        return cls(**data)


@dataclass
class InterviewSessionState:
    """Complete state of an interview session."""
    config: InterviewConfig
    question_bank: Dict[str, List[Question]] = field(default_factory=dict)  # category -> questions
    selected_questions: List[Question] = field(default_factory=list)
    current_question_index: int = 0
    follow_up_queue: List[Question] = field(default_factory=list)
    interview_history: List[Dict] = field(default_factory=list)
    performance_history: List[Dict] = field(default_factory=list)
    adaptive_state: Dict = field(default_factory=lambda: {
        "current_difficulty": "medium",
        "trend": "stable",  # improving, declining, stable
        "avg_score": 0
    })
    interview_complete: bool = False
    final_report: Optional[Dict] = None

    def to_dict(self) -> Dict:
        return {
            "config": self.config.to_dict(),
            "question_bank": {k: [q.to_dict() for q in v] for k, v in self.question_bank.items()},
            "selected_questions": [q.to_dict() for q in self.selected_questions],
            "current_question_index": self.current_question_index,
            "follow_up_queue": [q.to_dict() for q in self.follow_up_queue],
            "interview_history": self.interview_history,
            "performance_history": self.performance_history,
            "adaptive_state": self.adaptive_state,
            "interview_complete": self.interview_complete,
            "final_report": self.final_report
        }

    @classmethod
    def from_dict(cls, data: Dict) -> 'InterviewSessionState':
        config = InterviewConfig.from_dict(data["config"])
        question_bank = {k: [Question.from_dict(q) for q in v] for k, v in data.get("question_bank", {}).items()}
        selected_questions = [Question.from_dict(q) for q in data.get("selected_questions", [])]
        follow_up_queue = [Question.from_dict(q) for q in data.get("follow_up_queue", [])]
        return cls(
            config=config,
            question_bank=question_bank,
            selected_questions=selected_questions,
            current_question_index=data.get("current_question_index", 0),
            follow_up_queue=follow_up_queue,
            interview_history=data.get("interview_history", []),
            performance_history=data.get("performance_history", []),
            adaptive_state=data.get("adaptive_state", {"current_difficulty": "medium", "trend": "stable", "avg_score": 0}),
            interview_complete=data.get("interview_complete", False),
            final_report=data.get("final_report")
        )


# =============================================================================
# PERSONALITY PROMPTS
# =============================================================================

PERSONALITY_PROMPTS = {
    "Friendly": {
        "question_tone": "warm, encouraging, and conversational. Make the candidate feel comfortable.",
        "evaluation_style": "supportive and constructive. Highlight strengths first, then gently suggest improvements.",
        "follow_up_style": "curious and interested. Ask follow-ups that show genuine interest in their experience.",
        "feedback_tone": "positive and motivating. Frame feedback as growth opportunities."
    },
    "Standard": {
        "question_tone": "professional and balanced. Direct but not intimidating.",
        "evaluation_style": "objective and fair. Balance strengths and weaknesses equally.",
        "follow_up_style": "relevant and probing. Ask clarifying questions to assess depth.",
        "feedback_tone": "clear and actionable. Provide specific examples for improvement."
    },
    "Strict": {
        "question_tone": "challenging and demanding. Push the candidate to demonstrate deep knowledge.",
        "evaluation_style": "rigorous and critical. Hold high standards, point out gaps directly.",
        "follow_up_style": "intense and persistent. Drill down until satisfied with the answer.",
        "feedback_tone": "direct and uncompromising. Clearly state what was insufficient."
    },
    "FAANG": {
        "question_tone": "technically deep and structured. Focus on problem-solving, scalability, and trade-offs.",
        "evaluation_style": "calibrated to FAANG standards. Evaluate algorithmic thinking, system design, and communication.",
        "follow_up_style": "progressive complexity. Start simple, add constraints, ask for optimizations.",
        "feedback_tone": "calibrated and specific. Reference FAANG hiring bar expectations."
    },
    "Startup": {
        "question_tone": "practical and product-focused. Emphasize shipping, iteration, and business impact.",
        "evaluation_style": "pragmatic. Value speed, adaptability, and end-to-end ownership over perfection.",
        "follow_up_style": "scenario-based. Ask 'what would you do if...' production/constraint questions.",
        "feedback_tone": "action-oriented. Focus on what they'd actually build/do in a startup."
    }
}


# =============================================================================
# COMPANY-SPECIFIC PROMPTS
# =============================================================================

COMPANY_PROMPTS = {
    "Google": {
        "focus": "algorithmic thinking, scalability, data-driven decisions, Googley-ness (collaboration, humility)",
        "question_style": "open-ended technical problems, system design at scale, behavioral with data",
        "evaluation_criteria": "problem decomposition, trade-off analysis, communication, learning agility"
    },
    "Amazon": {
        "focus": "customer obsession, ownership, bias for action, dive deep, deliver results",
        "question_style": "LP-based behavioral, system design with operational excellence, practical coding",
        "evaluation_criteria": "leadership principles alignment, customer focus, operational thinking, results orientation"
    },
    "Microsoft": {
        "focus": "growth mindset, customer focus, diversity & inclusion, making a difference",
        "question_style": "collaborative problem solving, cloud/Azure scenarios, cross-team collaboration",
        "evaluation_criteria": "growth mindset evidence, technical breadth, collaboration, customer empathy"
    },
    "Meta": {
        "focus": "move fast, build awesome things, focus on impact, be open, meta",
        "question_style": "product sense, rapid prototyping, social impact, scaling social systems",
        "evaluation_criteria": "product intuition, speed of iteration, impact focus, technical depth"
    },
    "EA": {
        "focus": "player experience, creative problem solving, technical artistry, live services",
        "question_style": "game architecture, real-time systems, player-facing features, optimization",
        "evaluation_criteria": "game dev knowledge, performance optimization, player empathy, creativity"
    },
    "Uber": {
        "focus": "marketplace dynamics, real-time systems, global scale, safety, innovation",
        "question_style": "distributed systems, matching algorithms, geo-spatial, reliability engineering",
        "evaluation_criteria": "systems thinking, scale experience, safety mindset, data-driven"
    },
    "Flipkart": {
        "focus": "e-commerce scale, Indian market context, supply chain, fintech, innovation",
        "question_style": "high-scale catalog/search, payments, logistics, vernacular/regional challenges",
        "evaluation_criteria": "scale experience, local market understanding, problem-solving, ownership"
    },
    "Oracle": {
        "focus": "enterprise software, database internals, cloud infrastructure, customer success",
        "question_style": "database optimization, distributed systems, enterprise architecture, migrations",
        "evaluation_criteria": "deep technical expertise, enterprise mindset, reliability, customer focus"
    },
    "Salesforce": {
        "focus": "customer success, platform thinking, metadata-driven architecture, trust",
        "question_style": "multi-tenant architecture, platform extensibility, declarative vs programmatic",
        "evaluation_criteria": "platform thinking, customer obsession, scalability, security mindset"
    },
    "Generic": {
        "focus": "general software engineering competency, problem solving, communication",
        "question_style": "balanced mix of coding, system design, behavioral, domain knowledge",
        "evaluation_criteria": "technical fundamentals, problem-solving approach, communication, learning ability"
    }
}


# =============================================================================
# DIFFICULTY PROMPTS
# =============================================================================

DIFFICULTY_PROMPTS = {
    "Easy": {
        "question_complexity": "foundational concepts, basic implementations, straightforward scenarios",
        "follow_up_depth": "simple clarifications, one level deeper",
        "evaluation_rubric": "lenient - reward correct fundamentals, minor gaps acceptable"
    },
    "Medium": {
        "question_complexity": "real-world scenarios, trade-offs, multiple valid approaches, some ambiguity",
        "follow_up_depth": "2-3 levels deep, explore alternatives and edge cases",
        "evaluation_rubric": "balanced - expect solid reasoning, good communication, awareness of trade-offs"
    },
    "Hard": {
        "question_complexity": "complex distributed systems, novel problems, deep technical depth, significant ambiguity",
        "follow_up_depth": "extensive - push to limits, stress test assumptions, demand optimization",
        "evaluation_rubric": "strict - expect expert-level reasoning, clear trade-off articulation, innovation"
    },
    "Mixed": {
        "question_complexity": "progressive - start easy, ramp to medium, optionally hard",
        "follow_up_depth": "adaptive - match question difficulty",
        "evaluation_rubric": "adaptive - calibrate to question difficulty"
    }
}


# =============================================================================
# QUESTION BANK GENERATION PROMPTS
# =============================================================================

QUESTION_BANK_PROMPT = """\
Role: You are an expert interview question designer creating a comprehensive question bank.

Task: Generate a LARGE pool of diverse interview questions based on the candidate's resume.

Resume Text:
{resume_text}

Interview Mode: {mode}
Target Company: {company}
Difficulty Level: {difficulty}
Interviewer Personality: {personality}

Company Context:
{company_context}

Personality Context:
{personality_context}

Difficulty Context:
{difficulty_context}

Requirements:
- Generate {total_questions} questions TOTAL
- CRITICAL CATEGORY RULE: The candidate selected interview mode: "{mode}". If Mode is NOT "Mixed", EVERY generated question's "category" field MUST strictly match "{mode}" (e.g. if Mode is "Technical", category for ALL questions MUST be "technical"; if Mode is "HR", category MUST be "hr"; if Mode is "Project", category MUST be "project"; if Mode is "Resume", category MUST be "resume"; if Mode is "System Design", category MUST be "system_design"). Do NOT mix other question categories unless Mode is "Mixed".
- Distribute as follows:
  * Technical Questions: {tech_count} (algorithms, data structures, frameworks, languages, tools from resume)
  * Project Questions: {project_count} (deep dives into specific projects mentioned in resume)
  * Resume Questions: {resume_count} (clarifications, decisions, transitions, achievements from resume)
  * Behavioral Questions: {behavioral_count} (leadership, conflict, failure, growth, teamwork)
  * HR Questions: {hr_count} (motivation, culture fit, career goals, salary expectations)
  * System Design Questions: {system_design_count} (architecture, scalability, trade-offs - if relevant)

Each question must have:
1. Unique ID (auto-generated)
2. Question text
3. Category (technical, project, resume, behavioral, hr, system_design)
4. Difficulty (easy, medium, hard)
5. Tags (relevant keywords: e.g., ["python", "distributed-systems", "leadership"])
6. Company relevance (which companies this question is especially relevant for)

Format as JSON array of objects:
[
  {{
    "id": "q_001",
    "text": "Question text here",
    "category": "technical",
    "difficulty": "medium",
    "tags": ["python", "async"],
    "company_relevance": ["Google", "Generic"]
  }},
  ...
]

IMPORTANT:
- Questions must be SPECIFIC to this resume - reference actual projects, technologies, experiences
- Avoid generic questions that could apply to anyone
- Vary difficulty within each category
- Make questions feel like they come from the specified personality and company style
- Ensure NO two questions are similar or repetitive
- Generate FRESH questions every time - use the run_id for variation

Run ID: {run_id}
"""

FOLLOW_UP_PROMPT = """\
Role: You are an {personality} interviewer at {company} conducting a {difficulty} level interview.

Task: Generate 1-3 follow-up questions based on the candidate's answer.

Original Question:
{question}

Candidate's Answer:
{answer}

Candidate's Resume Context:
{resume_context}

Previous Q&A Context:
{history_context}

Company Style: {company_style}
Personality Style: {personality_style}
Difficulty Style: {difficulty_style}

Follow-up Types to Consider:
- deep_dive: "Can you walk me through the implementation of X?"
- clarification: "You mentioned Y - what specifically did you mean?"
- alternative: "What would you have done differently if constraint Z changed?"
- scaling: "How would this handle 100x the load?"
- trade_off: "What are the trade-offs between approach A and B?"
- debugging: "How would you debug this if it failed in production?"

Requirements:
- Generate 1-3 follow-ups (more for incomplete/weak answers, fewer for strong answers)
- Follow-ups must feel CONVERSATIONAL and NATURAL
- Reference specific details from their answer
- Match the company's interview style and personality
- Match the difficulty level
- Each follow-up should have a clear type

Format as JSON array:
[
  {{
    "text": "Follow-up question text",
    "type": "deep_dive",
    "difficulty": "medium"
  }},
  ...
]
"""

EVALUATION_PROMPT = """\
Role: You are a {personality} interviewer at {company} evaluating a {difficulty} level answer.

Task: Evaluate the candidate's answer thoroughly and fairly.

Question:
{question}

Answer:
{answer}

Question Category: {category}
Question Difficulty: {question_difficulty}

Company Evaluation Criteria: {company_criteria}
Personality Evaluation Style: {personality_style}
Difficulty Rubric: {difficulty_rubric}

Candidate's Resume Context:
{resume_context}

Evaluation Dimensions (score 0-100 each):
1. Technical Accuracy - Correctness, depth, relevance to question
2. Communication - Clarity, structure, articulation, conciseness
3. Confidence - Conviction, ownership, handling uncertainty
4. Clarity - Logical flow, easy to follow, well-structured
5. Behavioral Signals (for behavioral/HR questions) - Leadership, ownership, growth mindset, self-awareness

Return JSON:
{{
  "technical_accuracy": 85,
  "communication": 78,
  "confidence": 82,
  "clarity": 80,
  "behavioral_signals": 75,
  "summary": "Brief 2-3 sentence summary of the answer quality",
  "strengths": ["Specific strength 1", "Specific strength 2"],
  "weaknesses": ["Specific weakness 1", "Specific weakness 2"],
  "better_answer": "A concrete example of a stronger answer",
  "improvement_suggestions": ["Actionable suggestion 1", "Actionable suggestion 2"],
  "follow_up_warranted": true,
  "follow_up_reason": "Why follow-ups are needed (or not)"
}}
"""

FINAL_REPORT_PROMPT = """\
Role: You are a {personality} hiring manager at {company} making a final hiring decision.

Task: Generate a comprehensive final interview report.

Interview Configuration:
- Mode: {mode}
- Personality: {personality}
- Difficulty: {difficulty}
- Target Company: {company}
- Total Questions: {total_questions}

Complete Interview History:
{interview_history}

Candidate's Resume:
{resume_text}

Company Hiring Bar: {company_criteria}
Personality Feedback Style: {personality_style}

Generate a detailed report with:

1. OVERALL SCORE (0-100): Weighted average across all dimensions
2. TECHNICAL SCORE (0-100): Technical accuracy across all technical questions
3. COMMUNICATION SCORE (0-100): Communication across all answers
4. CONFIDENCE SCORE (0-100): Confidence across all answers
5. BEHAVIORAL SCORE (0-100): Behavioral signals (for behavioral/HR questions)
6. HIRING PROBABILITY (0-100%): Likelihood of receiving an offer at this company
7. STRONG AREAS: Top 5 strengths demonstrated
8. WEAK AREAS: Top 5 areas for improvement
9. IMPROVEMENT ROADMAP: Prioritized 30/60/90 day plan
10. MOST FREQUENTLY MISSED CONCEPTS: Concepts/skills that appeared weak across multiple questions
11. SUGGESTED STUDY PLAN: Specific resources, topics, practice recommendations
12. HIRING RECOMMENDATION: Strong Hire / Hire / Leaning Hire / Leaning No Hire / No Hire with justification

Format as JSON:
{{
  "overall_score": 78,
  "technical_score": 82,
  "communication_score": 75,
  "confidence_score": 80,
  "behavioral_score": 72,
  "hiring_probability": 75,
  "strong_areas": ["Area 1", "Area 2", ...],
  "weak_areas": ["Area 1", "Area 2", ...],
  "improvement_roadmap": {{
    "30_days": ["Action 1", "Action 2"],
    "60_days": ["Action 1", "Action 2"],
    "90_days": ["Action 1", "Action 2"]
  }},
  "most_frequently_missed_concepts": ["Concept 1", "Concept 2"],
  "suggested_study_plan": [
    {{"topic": "Topic", "resources": ["Resource 1", "Resource 2"], "priority": "High"}}
  ],
  "hiring_recommendation": "Hire - Strong technical foundation with good communication..."
}}
"""


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def get_llm():
    """Get LLM instance with fallback providers."""
    try:
        from llm_helper import get_llm as helper_get_llm
        return helper_get_llm()
    except ImportError:
        logger.error("Unable to import get_llm from llm_helper")
        return None


def _invoke_llm_json(prompt_template: PromptTemplate, variables: Dict) -> Any:
    """Invoke LLM and parse JSON response."""
    llm = get_llm()
    if llm is None:
        return {"error": "No LLM configured"}
    
    chain = prompt_template | llm
    result = chain.invoke(variables)
    content = result.content if hasattr(result, "content") else str(result)
    
    import re

    content = content.strip()
    fenced_match = re.search(r"```(?:json)?\s*(.*?)```", content, re.DOTALL | re.IGNORECASE)
    if fenced_match:
        content = fenced_match.group(1).strip()

    for candidate in (content,):
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass

    # Extract either a JSON array or object. Several prompts intentionally return arrays.
    for pattern in (r"\[.*\]", r"\{.*\}"):
        json_match = re.search(pattern, content, re.DOTALL)
        if json_match:
            try:
                return json.loads(json_match.group())
            except json.JSONDecodeError:
                logger.error(f"Failed to parse JSON from LLM response: {content[:500]}")
                return {"error": "Failed to parse LLM response"}
    return {"error": "No JSON found in response"}


def _invoke_llm_text(prompt_template: PromptTemplate, variables: Dict) -> str:
    """Invoke LLM and return text response."""
    llm = get_llm()
    if llm is None:
        return "⚠️ No LLM configured"
    
    chain = prompt_template | llm
    result = chain.invoke(variables)
    return result.content if hasattr(result, "content") else str(result)


# =============================================================================
# QUESTION BANK GENERATION
# =============================================================================

def generate_question_bank(
    resume_text: str,
    config: InterviewConfig
) -> Dict[str, List[Question]]:
    """Generate a large question bank categorized by type."""
    
    # Build context strings
    company_info = COMPANY_PROMPTS.get(config.company, COMPANY_PROMPTS["Generic"])
    personality_info = PERSONALITY_PROMPTS.get(config.personality, PERSONALITY_PROMPTS["Standard"])
    difficulty_info = DIFFICULTY_PROMPTS.get(config.difficulty, DIFFICULTY_PROMPTS["Mixed"])
    
    company_context = f"Focus: {company_info['focus']}\nQuestion Style: {company_info['question_style']}\nEvaluation: {company_info['evaluation_criteria']}"
    personality_context = f"Tone: {personality_info['question_tone']}\nFollow-up: {personality_info['follow_up_style']}"
    difficulty_context = f"Complexity: {difficulty_info['question_complexity']}\nFollow-up Depth: {difficulty_info['follow_up_depth']}"
    
    # Calculate distribution = config.distribution
    distribution = config.distribution
    total = sum(distribution.values())
    
    prompt = PromptTemplate(
        input_variables=[
            "resume_text", "mode", "company", "difficulty", "personality",
            "company_context", "personality_context", "difficulty_context",
            "total_questions", "tech_count", "project_count", "resume_count",
            "behavioral_count", "hr_count", "system_design_count", "run_id"
        ],
        template=QUESTION_BANK_PROMPT
    )
    
    variables = {
        "resume_text": resume_text[:15000],  # Limit context
        "mode": config.mode,
        "company": config.company,
        "difficulty": config.difficulty,
        "personality": config.personality,
        "company_context": company_context,
        "personality_context": personality_context,
        "difficulty_context": difficulty_context,
        "total_questions": total,
        "tech_count": distribution.get("technical", 0),
        "project_count": distribution.get("project", 0),
        "resume_count": distribution.get("resume", 0),
        "behavioral_count": distribution.get("behavioral", 0),
        "hr_count": distribution.get("hr", 0),
        "system_design_count": distribution.get("system_design", 0),
        "run_id": config.session_seed
    }
    
    result = _invoke_llm_json(prompt, variables)
    
    if "error" in result:
        logger.error(f"Question bank generation failed: {result['error']}")
        return _get_fallback_question_bank(resume_text, config)
    if isinstance(result, dict):
        result = result.get("questions") or result.get("question_bank") or result.get("items") or []
    
    # Parse questions into Question objects by category
    question_bank = {
        "technical": [],
        "project": [],
        "resume": [],
        "behavioral": [],
        "hr": [],
        "system_design": []
    }
    
    for q_data in result:
        if isinstance(q_data, dict):
            question = Question(
                id=q_data.get("id", f"q_{uuid.uuid4().hex[:8]}"),
                text=q_data.get("text", ""),
                category=q_data.get("category", "technical"),
                difficulty=q_data.get("difficulty", "medium"),
                tags=q_data.get("tags", []),
                company_relevance=q_data.get("company_relevance", [])
            )
            if question.category in question_bank:
                question_bank[question.category].append(question)
    
    # Ensure minimum questions per category
    for cat, count in distribution.items():
        if cat in question_bank and len(question_bank[cat]) < count:
            # Generate more for this category
            additional = _generate_category_questions(
                resume_text, config, cat, count - len(question_bank[cat])
            )
            question_bank[cat].extend(additional)
    
    return question_bank


def _generate_category_questions(
    resume_text: str,
    config: InterviewConfig,
    category: str,
    count: int
) -> List[Question]:
    """Generate additional questions for a specific category."""
    prompt_text = f"""Generate {count} {category} interview questions for a {config.personality} interviewer at {config.company}.
    Resume: {resume_text[:5000]}
    Difficulty: {config.difficulty}
    Return as JSON array with id, text, category, difficulty, tags, company_relevance."""
    
    prompt = PromptTemplate(
        input_variables=["resume_text", "category", "count", "company", "personality", "difficulty"],
        template=prompt_text
    )
    
    result = _invoke_llm_json(prompt, {
        "resume_text": resume_text[:5000],
        "category": category,
        "count": count,
        "company": config.company,
        "personality": config.personality,
        "difficulty": config.difficulty
    })
    
    questions = []
    if isinstance(result, dict):
        result = result.get("questions") or result.get("items") or []
    if "error" not in result:
        for q_data in result:
            if isinstance(q_data, dict):
                questions.append(Question(
                    id=q_data.get("id", f"q_{uuid.uuid4().hex[:8]}"),
                    text=q_data.get("text", ""),
                    category=category,
                    difficulty=q_data.get("difficulty", "medium"),
                    tags=q_data.get("tags", []),
                    company_relevance=q_data.get("company_relevance", [])
                ))
    return questions


def _get_fallback_question_bank(resume_text: str, config: InterviewConfig) -> Dict[str, List[Question]]:
    """Fallback question bank if LLM fails."""
    # Extract keywords from resume for basic personalization
    keywords = _extract_keywords(resume_text)
    if not keywords:
        keywords = ["your strongest technical skill", "your main project", "your recent experience", "system design", "problem solving"]
    project_templates = [
        "Walk me through your {kw} work end-to-end.",
        "What was the hardest technical decision in your {kw} work?",
        "How did you measure success for the work involving {kw}?",
        "What would you redesign in the {kw} implementation today?",
    ]
    technical_templates = [
        "Explain how you used {kw} and the trade-offs behind that choice.",
        "What are the failure modes you considered when working with {kw}?",
        "How would you optimize a production system that depends on {kw}?",
        "What fundamentals should an engineer understand before using {kw}?",
    ]
    resume_templates = [
        "What achievement best demonstrates your impact with {kw}?",
        "Why did you choose to highlight {kw} on your resume?",
        "What did you personally own in the work related to {kw}?",
        "What did you learn from the experience involving {kw}?",
    ]

    def build_questions(category: str, count: int, templates: List[str], difficulty: str) -> List[Question]:
        questions = []
        for i in range(count):
            kw = keywords[i % len(keywords)]
            template = templates[i % len(templates)]
            questions.append(Question(
                id=f"q_{category[:1]}_{i}",
                text=template.format(kw=kw),
                category=category,
                difficulty=difficulty,
                tags=[kw],
            ))
        return questions
    
    fallback_questions = {
        "technical": build_questions("technical", 20, technical_templates, "medium"),
        "project": build_questions("project", 20, project_templates, "medium"),
        "resume": build_questions("resume", 20, resume_templates, "easy"),
        "behavioral": [
            Question(id=f"q_b_{i}", text=text, category="behavioral", difficulty="medium", tags=["behavioral"])
            for i, text in enumerate([
                "Tell me about a time you faced a significant technical challenge.",
                "Describe a situation where you had to learn a new technology quickly.",
                "Tell me about a disagreement you had with a teammate.",
                "Describe a time you took ownership without being asked.",
                "Tell me about a time a project did not go as planned.",
                "How do you handle ambiguous requirements?",
                "Tell me about feedback that changed how you work.",
                "Describe a time you improved a process.",
                "Tell me about a time you helped someone else succeed.",
                "Describe a high-pressure deadline and how you handled it.",
            ])
        ],
        "hr": [
            Question(id=f"q_h_{i}", text=text, category="hr", difficulty="easy", tags=["hr"])
            for i, text in enumerate([
                "Why are you interested in this role?",
                "Where do you see yourself in 3 years?",
                "What kind of team helps you do your best work?",
                "What motivates you in a software engineering role?",
                "What are your salary or compensation expectations?",
                "Why are you considering a change right now?",
                "What would make this role a strong fit for you?",
                "How do you prefer to receive feedback?",
                "What are your strongest professional values?",
                "What questions would you ask your future manager?",
            ])
        ],
        "system_design": [
            Question(id=f"q_s_{i}", text=f"Design a scalable version of a system related to {keywords[i % len(keywords)]}.", category="system_design", difficulty="hard", tags=["architecture"])
            for i in range(10)
        ]
    }
    return fallback_questions


def _extract_keywords(text: str) -> List[str]:
    """Extract technical keywords from resume."""
    tech_keywords = [
        "python", "java", "javascript", "typescript", "go", "rust", "c++", "c#",
        "react", "vue", "angular", "node", "django", "flask", "spring", "fastapi",
        "aws", "gcp", "azure", "docker", "kubernetes", "terraform", "ansible",
        "postgresql", "mysql", "mongodb", "redis", "elasticsearch", "cassandra",
        "kafka", "rabbitmq", "grpc", "rest", "graphql", "microservices",
        "machine learning", "deep learning", "nlp", "computer vision", "tensorflow", "pytorch",
        "git", "ci/cd", "jenkins", "github actions", "gitlab",
        "system design", "distributed systems", "scalability", "concurrency"
    ]
    found = []
    text_lower = text.lower()
    for kw in tech_keywords:
        if kw in text_lower:
            found.append(kw)
    return found[:10]


# =============================================================================
# QUESTION SELECTION FOR SESSION
# =============================================================================

def select_questions_for_session(
    question_bank: Dict[str, List[Question]],
    config: InterviewConfig
) -> List[Question]:
    """Select and order questions for this interview session."""
    random.seed(config.session_seed)
    selected = []
    
    # Select from each category per distribution
    for category, count in config.distribution.items():
        if category in question_bank and question_bank[category]:
            available = question_bank[category][:]
            random.shuffle(available)
            selected.extend(available[:count])
    
    # If we need more questions, pull from any category
    if len(selected) < config.question_count:
        all_questions = []
        for cat_questions in question_bank.values():
            all_questions.extend(cat_questions)
        random.shuffle(all_questions)
        for q in all_questions:
            if q not in selected:
                selected.append(q)
            if len(selected) >= config.question_count:
                break
    
    # Shuffle final order but keep seed for reproducibility
    random.shuffle(selected)
    
    # Assign sequential IDs for session
    for i, q in enumerate(selected[:config.question_count]):
        q.id = f"session_q_{i}_{q.id}"
    
    return selected[:config.question_count]


# =============================================================================
# FOLLOW-UP GENERATION
# =============================================================================

def generate_follow_ups(
    question: Question,
    answer: str,
    resume_text: str,
    config: InterviewConfig,
    history: List[Dict]
) -> List[Question]:
    """Generate follow-up questions based on answer quality."""
    
    company_info = COMPANY_PROMPTS.get(config.company, COMPANY_PROMPTS["Generic"])
    personality_info = PERSONALITY_PROMPTS.get(config.personality, PERSONALITY_PROMPTS["Standard"])
    difficulty_info = DIFFICULTY_PROMPTS.get(config.difficulty, DIFFICULTY_PROMPTS["Mixed"])
    
    # Build history context
    history_context = ""
    if history:
        recent = history[-3:]
        history_context = "\n".join([
            f"Q: {h['question']}\nA: {h['answer'][:200]}..."
            for h in recent
        ])
    
    prompt = PromptTemplate(
        input_variables=[
            "question", "answer", "resume_context", "history_context",
            "company_style", "personality_style", "difficulty_style",
            "personality", "company", "difficulty"
        ],
        template=FOLLOW_UP_PROMPT
    )
    
    variables = {
        "question": question.text,
        "answer": answer,
        "resume_context": resume_text[:3000],
        "history_context": history_context,
        "company_style": company_info['question_style'],
        "personality_style": personality_info['follow_up_style'],
        "difficulty_style": difficulty_info['follow_up_depth'],
        "personality": config.personality,
        "company": config.company,
        "difficulty": config.difficulty
    }
    
    result = _invoke_llm_json(prompt, variables)
    if isinstance(result, dict) and "error" not in result:
        result = result.get("follow_ups") or result.get("questions") or result.get("items") or []
    
    follow_ups = []
    if "error" not in result and isinstance(result, list):
        for i, fu_data in enumerate(result[:3]):  # Max 3 follow-ups
            follow_ups.append(Question(
                id=f"fu_{question.id}_{i}",
                text=fu_data.get("text", ""),
                category=question.category,
                difficulty=fu_data.get("difficulty", question.difficulty),
                tags=question.tags + ["follow_up"],
                company_relevance=question.company_relevance,
                is_follow_up=True,
                parent_question_id=question.id,
                follow_up_type=fu_data.get("type", "deep_dive")
            ))
    
    return follow_ups


# =============================================================================
# ANSWER EVALUATION
# =============================================================================

def evaluate_interview_answer(
    question: Question,
    answer: str,
    resume_text: str,
    config: InterviewConfig
) -> Dict:
    """Evaluate an interview answer with full context."""
    
    company_info = COMPANY_PROMPTS.get(config.company, COMPANY_PROMPTS["Generic"])
    personality_info = PERSONALITY_PROMPTS.get(config.personality, PERSONALITY_PROMPTS["Standard"])
    difficulty_info = DIFFICULTY_PROMPTS.get(config.difficulty, DIFFICULTY_PROMPTS["Mixed"])
    
    prompt = PromptTemplate(
        input_variables=[
            "question", "answer", "category", "question_difficulty",
            "company_criteria", "personality_style", "difficulty_rubric",
            "resume_context", "personality", "company", "difficulty"
        ],
        template=EVALUATION_PROMPT
    )
    
    variables = {
        "question": question.text,
        "answer": answer,
        "category": question.category,
        "question_difficulty": question.difficulty,
        "company_criteria": company_info['evaluation_criteria'],
        "personality_style": personality_info['evaluation_style'],
        "difficulty_rubric": difficulty_info['evaluation_rubric'],
        "resume_context": resume_text[:3000],
        "personality": config.personality,
        "company": config.company,
        "difficulty": config.difficulty
    }
    
    result = _invoke_llm_json(prompt, variables)
    
    if "error" in result:
        return _get_fallback_evaluation()
    
    # Ensure all fields present
    defaults = {
        "technical_accuracy": 50,
        "communication": 50,
        "confidence": 50,
        "clarity": 50,
        "behavioral_signals": 50,
        "summary": "Evaluation completed.",
        "strengths": [],
        "weaknesses": [],
        "better_answer": "N/A",
        "improvement_suggestions": [],
        "follow_up_warranted": False,
        "follow_up_reason": ""
    }
    for key, default in defaults.items():
        if key not in result:
            result[key] = default
    
    return result


def _get_fallback_evaluation() -> Dict:
    return {
        "technical_accuracy": 50,
        "communication": 50,
        "confidence": 50,
        "clarity": 50,
        "behavioral_signals": 50,
        "summary": "Unable to complete detailed evaluation.",
        "strengths": ["Provided an answer"],
        "weaknesses": ["Evaluation system unavailable"],
        "better_answer": "N/A",
        "improvement_suggestions": ["Try again later"],
        "follow_up_warranted": False,
        "follow_up_reason": "System error"
    }


# =============================================================================
# ADAPTIVE DIFFICULTY
# =============================================================================

def update_adaptive_state(
    adaptive_state: Dict,
    evaluation: Dict,
    question: Question
) -> Dict:
    """Update adaptive difficulty state based on performance."""
    scores = [
        evaluation.get("technical_accuracy", 50),
        evaluation.get("communication", 50),
        evaluation.get("confidence", 50),
        evaluation.get("clarity", 50)
    ]
    avg_score = sum(scores) / len(scores)
    
    # Update running average (exponential moving average)
    alpha = 0.3
    prev_avg = adaptive_state.get("avg_score", 50)
    new_avg = alpha * avg_score + (1 - alpha) * prev_avg
    
    # Determine trend
    if new_avg > prev_avg + 5:
        trend = "improving"
    elif new_avg < prev_avg - 5:
        trend = "declining"
    else:
        trend = "stable"
    
    # Adjust difficulty
    current_diff = adaptive_state.get("current_difficulty", "medium")
    if new_avg > 80 and current_diff != "hard":
        new_diff = "hard" if current_diff == "medium" else "medium"
    elif new_avg < 40 and current_diff != "easy":
        new_diff = "easy" if current_diff == "medium" else "medium"
    else:
        new_diff = current_diff
    
    return {
        "current_difficulty": new_diff,
        "trend": trend,
        "avg_score": round(new_avg, 1)
    }


# =============================================================================
# FINAL REPORT GENERATION
# =============================================================================

def generate_final_report(
    interview_history: List[Dict],
    config: InterviewConfig,
    resume_text: str
) -> Dict:
    """Generate comprehensive final interview report."""
    
    company_info = COMPANY_PROMPTS.get(config.company, COMPANY_PROMPTS["Generic"])
    personality_info = PERSONALITY_PROMPTS.get(config.personality, PERSONALITY_PROMPTS["Standard"])
    
    # Format history for prompt
    history_text = ""
    for i, h in enumerate(interview_history):
        eval_data = h.get("evaluation_data", {})
        history_text += f"\n--- Question {i+1} ({h['question_category']}) ---\n"
        history_text += f"Q: {h['question']}\n"
        history_text += f"A: {h['answer']}\n"
        history_text += f"Scores: Tech={eval_data.get('technical_accuracy',0)}, Comm={eval_data.get('communication',0)}, Conf={eval_data.get('confidence',0)}, Clarity={eval_data.get('clarity',0)}\n"
        history_text += f"Summary: {eval_data.get('summary','')}\n"
    
    prompt = PromptTemplate(
        input_variables=[
            "mode", "personality", "difficulty", "company", "total_questions",
            "interview_history", "resume_text", "company_criteria", "personality_style"
        ],
        template=FINAL_REPORT_PROMPT
    )
    
    variables = {
        "mode": config.mode,
        "personality": config.personality,
        "difficulty": config.difficulty,
        "company": config.company,
        "total_questions": len(interview_history),
        "interview_history": history_text,
        "resume_text": resume_text[:5000],
        "company_criteria": company_info['evaluation_criteria'],
        "personality_style": personality_info['feedback_tone']
    }
    
    result = _invoke_llm_json(prompt, variables)
    
    if "error" in result:
        return _generate_fallback_report(interview_history, config)
    
    return result


def _generate_fallback_report(interview_history: List[Dict], config: InterviewConfig) -> Dict:
    """Generate basic report from scores if LLM fails."""
    if not interview_history:
        return {"overall_score": 0, "error": "No interview history"}
    
    tech_scores = []
    comm_scores = []
    conf_scores = []
    clarity_scores = []
    behavioral_scores = []
    
    for h in interview_history:
        eval_data = h.get("evaluation_data", {})
        tech_scores.append(eval_data.get("technical_accuracy", 50))
        comm_scores.append(eval_data.get("communication", 50))
        conf_scores.append(eval_data.get("confidence", 50))
        clarity_scores.append(eval_data.get("clarity", 50))
        behavioral_scores.append(eval_data.get("behavioral_signals", 50))
    
    overall = sum(tech_scores + comm_scores + conf_scores + clarity_scores) / (len(tech_scores) * 4)
    
    return {
        "overall_score": round(overall),
        "technical_score": round(sum(tech_scores) / len(tech_scores)) if tech_scores else 0,
        "communication_score": round(sum(comm_scores) / len(comm_scores)) if comm_scores else 0,
        "confidence_score": round(sum(conf_scores) / len(conf_scores)) if conf_scores else 0,
        "behavioral_score": round(sum(behavioral_scores) / len(behavioral_scores)) if behavioral_scores else 0,
        "hiring_probability": round(overall),
        "strong_areas": ["Completed interview"],
        "weak_areas": ["Detailed analysis unavailable"],
        "improvement_roadmap": {"30_days": ["Review fundamentals"], "60_days": ["Practice mock interviews"], "90_days": ["Advanced topics"]},
        "most_frequently_missed_concepts": [],
        "suggested_study_plan": [],
        "hiring_recommendation": f"Leaning Hire - Overall score: {round(overall)}%"
    }


# =============================================================================
# LEGACY COMPATIBILITY FUNCTIONS
# =============================================================================

def generate_interview_questions(resume_text: str, mode: str) -> str:
    """Legacy function - generates questions in old format for backward compatibility."""
    config = InterviewConfig(mode=mode)
    question_bank = generate_question_bank(resume_text, config)
    selected = select_questions_for_session(question_bank, config)
    return "\n".join([f"Question {i+1}: {q.text}" for i, q in enumerate(selected)])


def evaluate_interview_answer_legacy(question: str, answer: str) -> str:
    """Legacy function - evaluates answer in old format."""
    q_obj = Question(id="legacy", text=question, category="technical", difficulty="medium")
    config = InterviewConfig()
    result = evaluate_interview_answer(q_obj, answer, "", config)
    
    # Format as old text format
    return f"""Technical Accuracy score: {result.get('technical_accuracy', 50)}
Communication score: {result.get('communication', 50)}
Confidence score: {result.get('confidence', 50)}
Clarity score: {result.get('clarity', 50)}

Strengths:
{chr(10).join(['- ' + s for s in result.get('strengths', [])])}

Weaknesses:
{chr(10).join(['- ' + w for w in result.get('weaknesses', [])])}

Better answer example:
{result.get('better_answer', 'N/A')}

Improvement suggestions:
{chr(10).join(['- ' + s for s in result.get('improvement_suggestions', [])])}"""


def summarize_interview_report(interview_history: list, interview_mode: str) -> dict:
    """Legacy function - generates final report in old format."""
    config = InterviewConfig(mode=interview_mode)
    # Need resume text - try to get from session or use empty
    resume_text = ""
    report = generate_final_report(interview_history, config, resume_text)
    
    # Convert to old format
    return {
        "overall_score": report.get("overall_score", 0),
        "technical_score": report.get("technical_score", 0),
        "communication_score": report.get("communication_score", 0),
        "confidence_score": report.get("confidence_score", 0),
        "strong_areas": report.get("strong_areas", []),
        "weak_areas": report.get("weak_areas", []),
        "improvement_plan": report.get("improvement_roadmap", {}),
        "hiring_recommendation": report.get("hiring_recommendation", "")
    }


def transcribe_audio_file(audio_path: str) -> str:
    """Transcribe audio file using OpenAI Whisper."""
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
