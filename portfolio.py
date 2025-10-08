# app/portfolio.py

import re
import uuid
from pathlib import Path
import chromadb
# pip install langchain-community pypdf
from langchain_community.document_loaders import PyPDFLoader


class Portfolio:
    def __init__(self, file_path="resource/SJ_Resume.pdf"):
        base_dir = Path(__file__).resolve().parent  # …/app
        self.file_path = base_dir / file_path

        self.chroma_client = chromadb.PersistentClient('vectorstore')
        self.collection = self.chroma_client.get_or_create_collection(name="portfolio")

    def _extract_links(self, text: str):
        urls = re.findall(r"https?://[^\s)>\]]+", text)
        urls = [u.rstrip(".,);]") for u in urls]
        unique = list(dict.fromkeys(urls))  # de-dupe keeping order

        # prioritize GitHub/portfolio-like links
        def key(u: str):
            ulow = u.lower()
            priority = any(x in ulow for x in ["github.com", "linkedin.com/in", "read.cv", "portfolio"])
            return (not priority, u)  # priority first, then alpha
        return sorted(unique, key=key)

    def load_portfolio(self):
        """Index the resume PDF into Chroma (idempotent-ish)."""
        if not self.collection.count():
            if not self.file_path.exists():
                raise FileNotFoundError(f"Resume not found at: {self.file_path}")

            loader = PyPDFLoader(str(self.file_path))
            docs = loader.load()  # list of Document objects (one per page)
            full_text = "\n".join(d.page_content for d in docs)
            links = self._extract_links(full_text)

            # add each page as a separate doc for better retrieval
            for d in docs:
                self.collection.add(
                    documents=[d.page_content],
                    metadatas=[{"links": links}],
                    ids=[str(uuid.uuid4())]
                )

    def query_links(self, skills):
        """Return metadata (links) for top matches to the provided skills/query terms."""
        query_texts = skills if isinstance(skills, list) else [str(skills)]
        res = self.collection.query(query_texts=query_texts, n_results=2)
        return res.get("metadatas", [])

