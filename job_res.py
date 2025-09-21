import os
from typing import Literal
from tavily import TavilyClient
# from duckduckgo_search import DDGS

from langchain_openai import ChatOpenAI
from deepagents import create_deep_agent
from langchain_ollama import ChatOllama
from dotenv import load_dotenv

load_dotenv()

# Initialize Tavily client for job search
tavily_client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
# duckduckgo_client = DDGS()
openai_model = ChatOpenAI(model="gpt-4", temperature=0.3, max_tokens=1024)
ollama_model = ChatOllama(model="llama3.2:latest", temperature=0.3, max_tokens=1024)

# ---- Tools ----
def job_search(
    query: str,
    max_results: int = 5,
    topic: Literal["general", "news", "finance"] = "general",
    include_raw_content: bool = False,
):
    """Search for job postings online"""
    search_docs = tavily_client.search(
        query,
        max_results=max_results,
        include_raw_content=include_raw_content,
        topic=topic,
    )
    return search_docs

# ---- Sub-Agents ----
job_finder_prompt = """You are a job finder agent.
Search for job postings based on the user’s role, location, and preferences.
Return a structured list of jobs with: Title, Company, Location, and Job URL.
"""
job_finder_subagent = {
    "name": "job-finder",
    "description": "Finds job postings online",
    "prompt": job_finder_prompt,
    "tools": ["job_search"],
}

job_filter_prompt = """You are a job filter agent.
Evaluate the jobs in `jobs_list.md` against the user’s preferences (skills, experience, location, remote/hybrid, salary expectations).
Write to `shortlisted_jobs.md` with only the jobs that best fit the user profile.
Explain why each job was selected.
"""
job_filter_subagent = {
    "name": "job-filter",
    "description": "Filters jobs according to user’s criteria",
    "prompt": job_filter_prompt,
}

cover_letter_prompt = """You are a cover letter writing assistant.
For each job in `shortlisted_jobs.md`, generate a tailored cover letter in professional tone.
Save each letter as a separate file (e.g., `cover_letter_[company].md`).
Highlight the user’s skills and why they are a good fit.
"""
cover_letter_subagent = {
    "name": "cover-letter-writer",
    "description": "Writes tailored cover letters for shortlisted jobs",
    "prompt": cover_letter_prompt,
}

# ---- Main Agent ----
job_instructions = """You are a Job Application Assistant.

Your responsibilities:
1. Use the job-finder to collect potential jobs.
2. Store all results in `jobs_list.md`.
3. Call the job-filter agent to shortlist the best matches into `shortlisted_jobs.md`.
4. For each shortlisted job, call the cover-letter-writer agent to generate a tailored cover letter.
5. At the end, present the user with a summary of shortlisted jobs + generated cover letters.

Be structured and professional at all times. Final answers should be clear and actionable.
"""

# Create Deep Agent
job_application_agent = create_deep_agent(
    [job_search],
    job_instructions,
    subagents=[job_finder_subagent, job_filter_subagent, cover_letter_subagent],
    model=ollama_model,  # You can switch between openai_model and ollama_model here
).with_config({"recursion_limit": 1000})


# ---- Example Usage ----
if __name__ == "__main__":
    print("🔎 Running Job Application Assistant...")
    query = "Data Scientist jobs in Bangalore remote hybrid"
    
    response = job_application_agent.invoke(
        {"messages": [("user", f"Find me {query} and generate cover letters for me. My skills: Python, Machine Learning, SQL, 4 years of experience. Salary expectation: 18-22 LPA.")]}
    )
    
    print("\n📄 Final Output:")
    print(response["messages"][-1].content)
