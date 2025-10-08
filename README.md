# HireConnect AI — Email Generator

Streamlit app that scrapes a job post, extracts the key requirements with an LLM, pulls relevant snippets from your resume PDF, and drafts a concise cold email with your resume.

## Features

* Load a job URL and extract role / skills / description 
* Index a resume PDF (resource/SJ_Resume.pdf) and retrieve top-k snippets 
* Generate a tailored cold email using Groq Llama 3.1 via LangChain
* Simple local vector DB with Chroma

### App Demo
#### Step 1: Put links into search box:
![Home screen](resource/app_before.png)

#### Step 2: Click Submit:
Generate cold email based on default resume file in resource folder
![Home screen](resource/app_after.png)

### Repo Layout
<pre>
.
├── main.py                # Streamlit entry point
├── chains.py              # LLM chains: extraction + email writer
├── portfolio.py           # resume vector store 
├── utils.py               # helpers (e.g., clean_text)
├── resource/
│   └── SJ_Resume.pdf      # your resume (PDF)
├── requirements.txt
└── .gitignore

</pre>

