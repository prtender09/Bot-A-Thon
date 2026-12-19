import os
import math
import re
from collections import Counter

from pypdf import PdfReader

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PDF_PATH = os.path.join(BASE_DIR, "R25_Regulations.pdf")
CHUNK_WORDS = 120
CHUNK_OVERLAP = 25
TOKEN_PATTERN = re.compile(r"[a-z0-9]+")
STOP_WORDS = {
    "a", "about", "an", "and", "are", "as", "at", "be", "can", "could",
    "do", "does", "for", "from", "give", "has", "have", "how", "i", "in",
    "is", "it", "me", "of", "on", "or", "please", "tell", "that", "the",
    "their", "there", "these", "this", "to", "was", "what", "when", "where",
    "which", "who", "why", "with", "would", "you",
}
GENERIC_QUERY_TERMS = {"minimum", "maximum", "requirement", "requirements"}
TERM_ALIASES = {
    "certification": "certif",
    "certifications": "certif",
    "certificate": "certif",
    "certificates": "certif",
    "certified": "certif",
}


def _tokens(text):
    return [
        TERM_ALIASES.get(token, token)
        for token in TOKEN_PATTERN.findall(text.lower())
        if token not in STOP_WORDS
    ]


def _make_chunks(regulations):
    chunks = []
    step = CHUNK_WORDS - CHUNK_OVERLAP

    for page in regulations:
        words = page["content"].split()
        for start in range(0, len(words), step):
            content = " ".join(words[start:start + CHUNK_WORDS])
            if content:
                chunks.append({"page": page["page"], "content": content})

    return chunks


def load_regulations():
    reader = PdfReader(PDF_PATH)
    regulations = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text()
        if text:
            regulations.append({"page": page_number, "content": text})
    return regulations


def search_regulations(question, regulations, limit=6):
    """Return the most relevant overlapping PDF text chunks using BM25."""
    query_tokens = [
        token for token in _tokens(question)
        if token not in GENERIC_QUERY_TERMS
    ]
    if not query_tokens:
        return []

    chunks = _make_chunks(regulations)
    if not chunks:
        return []

    tokenized_chunks = [_tokens(chunk["content"]) for chunk in chunks]
    document_frequencies = Counter(
        token for tokens in tokenized_chunks for token in set(tokens)
    )
    average_length = sum(map(len, tokenized_chunks)) / len(tokenized_chunks)
    document_count = len(chunks)
    query_terms = set(query_tokens)
    scored = []

    for chunk, tokens in zip(chunks, tokenized_chunks):
        frequencies = Counter(tokens)
        score = 0.0
        matched_terms = 0

        for term in query_terms:
            term_frequency = frequencies[term]
            if not term_frequency:
                continue
            matched_terms += 1
            inverse_document_frequency = math.log(
                1 + (document_count - document_frequencies[term] + 0.5)
                / (document_frequencies[term] + 0.5)
            )
            length_normalizer = term_frequency + 1.5 * (
                1 - 0.75 + 0.75 * len(tokens) / average_length
            )
            score += inverse_document_frequency * (
                term_frequency * 2.5 / length_normalizer
            )

        if score > 0:
            scored.append({
                **chunk,
                "score": score,
                "matched_terms": matched_terms,
            })

    scored.sort(key=lambda result: result["score"], reverse=True)
    return scored[:limit]

if __name__ == "__main__":
    regulations = load_regulations()

    print("R25 Regulations loaded successfully!")
    print("Total pages:", len(regulations))
    print("Total characters:", sum(
        len(page["content"]) for page in regulations
    ))

    while True:
        question = input("\nAsk a question (type 'exit' to quit): ")

        if question.lower() == "exit":
            break

        results = search_regulations(question, regulations)

        if results:
            print("\nRelevant pages found:")

            for result in results:
                print(f"\nPage {result['page']} | Score: {result['score']}")
                print(result["content"][:700])
        else:
            print("No relevant information found.")