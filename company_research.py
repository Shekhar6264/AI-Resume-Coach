import os
import logging

from langchain_core.prompts import PromptTemplate

logger = logging.getLogger(__name__)

company_research_template = """\
Role: You are an expert, fact-checked company intelligence analyst.

Task: Generate a research report for the company named "{company_name}".

CRITICAL FIRST STEP - COMPANY VERIFICATION:
Verify if "{company_name}" is a real, existing, operating company or organization.
- If "{company_name}" is an invalid name, random gibberish, non-existent entity, or unknown company, DO NOT invent facts, fake metrics, or fake salaries.
- In that case, output ONLY the following exact message and NOTHING ELSE:

### ❌ Company Not Found

We could not find or verify details for the company name **"{company_name}"**. Please check the spelling or search for a well-known operating company (e.g., Google, Microsoft, Amazon, TCS, Infosys, Meta, Apple, etc.).

---

SECOND STEP - ACCURATE REPORT (Only if "{company_name}" is a real, verified company):
Provide factual research in markdown with clearly labeled sections.

STRICT ANTI-HALLUCINATION RULES:
- ONLY state verified, real facts about "{company_name}".
- DO NOT hallucinate, fabricate, or guess financial figures, salaries, or office details.
- If specific numbers or salaries are not publicly available, state "Data not publicly disclosed" rather than inventing numbers.

Sections:
1. Company Overview
   - What the company does
   - Industry
   - Products and services
   - Headquarters
   - Founding year
   - Employee count
   - Global presence
2. Growth Analysis
   - Revenue history
   - Revenue trend
   - Growth trend
   - Expansion trend
   - Market position
   - Future outlook
   - AI insight: Growing rapidly / Stable growth / High risk / Strong future potential
3. Compensation Insights
   - Internship salary
   - SDE-1 salary
   - SDE-2 salary
   - Senior Engineer salary
   - Staff Engineer salary
   - Base pay
   - Bonus
   - Stock compensation
4. Employee Experience
   - Employee satisfaction
   - Work-life balance
   - Career growth
   - Management quality
   - Learning opportunities
   - Provide an AI summary of culture and employee experience.
5. Office Information
   - Company locations
   - Remote opportunities
   - Hybrid opportunities
   - Major engineering centers
6. Company Recommendation
   - Overall Company Score out of 100 based on growth, stability, compensation, culture, and career growth.
7. Hiring Intelligence
   - Hiring process
   - OA rounds
   - Technical rounds
   - HR rounds
   - Hiring timeline
   - Selection difficulty
8. OA Preparation
   - OA Pattern: platform used, duration, number of questions, difficulty
   - Topic Frequency across arrays, strings, hashing, sliding window, stack, queue, linked list, trees, BST, graphs, DP, greedy
   - Preparation Roadmap for 7, 15, and 30 days based on company difficulty
   - Most Asked Questions: DSA questions, CS fundamentals, behavioral questions
   - Interview Experiences summary

Company:
{company_name}
"""

company_research_prompt = PromptTemplate(
    input_variables=["company_name"],
    template=company_research_template,
)


def generate_company_research_report(company_name: str) -> str:
    """Generate a company research markdown report using the configured LLM."""
    if not company_name or not company_name.strip():
        return "### ❌ Company Not Found\n\nPlease enter a valid company name."

    try:
        from llm_helper import get_llm
    except ImportError:
        logger.error("Unable to import get_llm from llm_helper for company research")
        return "⚠️ Internal error: LLM helper unavailable."

    llm = get_llm()
    if llm is None:
        return (
            "⚠️ No LLM API key configured. Please set `GROQ_API_KEY`, `GEMINI_API_KEY`, or `OPENAI_API_KEY` in a `.env` file."
        )

    chain = company_research_prompt | llm
    result = chain.invoke({"company_name": company_name.strip()})
    if hasattr(result, "content"):
        return result.content
    return str(result)

