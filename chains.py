import os
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.exceptions import OutputParserException
from dotenv import load_dotenv

load_dotenv()

class Chain:
    def __init__(self):
        self.llm = ChatGroq(temperature=0, groq_api_key=os.getenv("GROQ_API_KEY"), model_name="llama-3.1-8b-instant")

    def extract_jobs(self, cleaned_text):
        prompt_extract = PromptTemplate.from_template(
            """
            ### SCRAPED TEXT FROM WEBSITE:
            {page_data}
            ### INSTRUCTION:
            The scraped text is from the career's page of a website.
            Your job is to extract the job postings and return them in JSON format containing the following keys: `role`, `experience`, `skills` and `description`.
            Only return the valid JSON.
            ### VALID JSON (NO PREAMBLE):
            """
        )
        chain_extract = prompt_extract | self.llm
        res = chain_extract.invoke(input={"page_data": cleaned_text})
        try:
            json_parser = JsonOutputParser()
            res = json_parser.parse(res.content)
        except OutputParserException:
            raise OutputParserException("Context too big. Unable to parse jobs.")
        return res if isinstance(res, list) else [res]

    def write_mail(self, job, links, resume_snippets: str = ""):
        # --- normalize job fields ---
        if isinstance(job, dict):
            job_role = job.get("role", "")
            skills = job.get("skills", [])
            job_skills = ", ".join(skills) if isinstance(skills, (list, tuple)) else str(skills)
            job_description_snippet = job.get("description", "")
        else:
            job_role = ""
            job_skills = ""
            job_description_snippet = str(job)

        # --- flatten links to a list[str] ---
        def _flatten(x):
            if x is None:
                return []
            if isinstance(x, str):
                return [x]
            if isinstance(x, dict):
                return _flatten(x.get("links")) or [str(x)]
            if isinstance(x, (list, tuple, set)):
                out = []
                for y in x: out.extend(_flatten(y))
                return out
            return [str(x)]

        link_list = []
        seen = set()
        for u in _flatten(links):
            if u not in seen:
                link_list.append(u); seen.add(u)
        link_str = "\n".join(link_list)

        # --- revised prompt with resume support ---
        prompt_email = PromptTemplate.from_template(
            """
            You are an AI assistant that helps write personalized cold emails for job applications.
            Your goal is to write a concise and compelling email highlighting the applicant's relevant experience
            based on the provided job description, and snippets from their resume

            Here is the job description information:
            Role: {job_role}
            Skills Required: {job_skills}
            Job Description Snippet: {job_description_snippet}

            Here are relevant snippets from the applicant's resume:
            {resume_snippets}

            Here are relevant links:
            {link_list}

            Write a cold email from the applicant (Yujia Jin) to the hiring manager for this role.
            Focus on connecting the applicant's resume highlights to the job requirements.
            Keep the email professional and to the point.
            Include a clear subject line.

            Subject: Application for {job_role} - Yujia Jin

            Dear Hiring Manager,

            [Write the email body here, referencing the job requirements, resume snippets]

            Sincerely,
            Yujia Jin
            Do not provide a preamble.
            ### EMAIL (NO PREAMBLE):
            """
        )

        chain_email = prompt_email | self.llm
        res = chain_email.invoke({
            "job_role": job_role,
            "job_skills": job_skills,
            "job_description_snippet": job_description_snippet,
            "resume_snippets": resume_snippets,
            "link_list": link_str,
        })
        return res.content


if __name__ == "__main__":
    print(os.getenv("GROQ_API_KEY"))