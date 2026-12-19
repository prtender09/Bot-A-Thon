import json
import re
import sys
import threading
from typing import Callable
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from knowledge import load_regulations, search_regulations

MODEL = "llama3.2:1b"
OLLAMA_CHAT_URL = "http://localhost:11434/api/chat"
NOT_FOUND = "I couldn't find that information in the R25 Regulations PDF."
GREETINGS = {"hi", "hie", "hey", "hello", "hiya", "heya"}
GREETING_SMALL_TALK = {"how", "are", "you", "there", "thanks", "thank"}
MAX_CONTEXT_CHARS = 6500
DETAILED_REQUEST_TERMS = {
    "all", "complete", "comprehensive", "detailed", "details", "every",
    "everything", "full", "list",
}


def _is_greeting(question):
    words = re.findall(r"[a-z]+", question.lower())
    normalized_words = [
        re.sub(r"(.)\1{2,}", r"\1\1", word) for word in words
    ]
    normalized_words = [
        "hi" if word == "hie" or word.startswith("hiee") else word
        for word in normalized_words
    ]
    return (
        bool(normalized_words)
        and normalized_words[0] in GREETINGS
        and all(
            word in GREETINGS or word in GREETING_SMALL_TALK
            for word in normalized_words
        )
    )


def answer_question(
    question, regulations, on_token: Callable[[str], None] | None = None
):
    if _is_greeting(question):
        return (
            "Hi! I'm your R25 bot. Ask me about information in the R25 PDF, "
            "and I'll answer using that document."
        )

    detailed_request = bool(
        set(re.findall(r"[a-z]+", question.lower())) & DETAILED_REQUEST_TERMS
    )
    results = search_regulations(
        question, regulations, limit=8 if detailed_request else 3
    )
    if not results:
        return NOT_FOUND

    context_parts = []
    context_pages = set()
    context_size = 0
    max_context_chars = 12000 if detailed_request else MAX_CONTEXT_CHARS
    for result in results:
        passage = f"[Page {result['page']}]\n{result['content']}"
        if context_size + len(passage) > max_context_chars:
            break
        context_parts.append(passage)
        context_pages.add(result["page"])
        context_size += len(passage)
    context = "\n\n".join(context_parts)

    payload = {
        "model": MODEL,
        "stream": True,
        "keep_alive": "30m",
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a helpful R25 document assistant. Answer naturally "
                    "and with enough detail to fully address the question. Use "
                    "only facts explicitly supported by the supplied PDF passages; "
                    "never fill gaps with general knowledge or invented rules. "
                    f"If the passages do not answer the question, say: {NOT_FOUND} "
                    "Cite relevant PDF page numbers in your answer."
                ),
            },
            {
                "role": "user",
                "content": f"PDF excerpts:\n{context}\n\nQuestion: {question}",
            },
        ],
        "options": {
            "temperature": 0,
            "num_ctx": 3072,
            "num_predict": 1024 if detailed_request else 512,
        },
    }
    request = Request(
        OLLAMA_CHAT_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        message_parts = []
        with urlopen(request, timeout=180) as response:
            for line in response:
                if not line.strip():
                    continue
                result = json.loads(line.decode("utf-8"))
                if "error" in result:
                    raise RuntimeError(f"Ollama error: {result['error']}")
                content = result.get("message", {}).get("content", "")
                if content:
                    message_parts.append(content)
                    if on_token is not None:
                        on_token(content)
    except HTTPError as error:
        details = error.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Ollama returned HTTP {error.code}: {details}") from error
    except URLError as error:
        raise RuntimeError(
            "Could not connect to Ollama at http://localhost:11434. "
            "Make sure Ollama is running."
        ) from error

    message = "".join(message_parts).strip()
    if not message:
        raise RuntimeError("Ollama returned an empty answer.")

    source_pages = ", ".join(
        str(page) for page in sorted(context_pages)
    )
    answer = f"{message}\n\nSource: R25_Regulations.pdf, page(s) {source_pages}."
    if on_token is not None:
        on_token(f"\n\nSource: R25_Regulations.pdf, page(s) {source_pages}.")
    return answer


def _show_thinking(stop_event):
    frames = ("Thinking", "Thinking.", "Thinking..", "Thinking...")
    index = 0
    while not stop_event.is_set():
        sys.stdout.write(f"\rBot: {frames[index % len(frames)]}   ")
        sys.stdout.flush()
        index += 1
        if stop_event.wait(0.35):
            break
    sys.stdout.write("\r" + " " * 24 + "\r")
    sys.stdout.flush()


def main():
    regulations = load_regulations()
    print(f"R25 Regulations bot ready ({len(regulations)} PDF pages).")
    print("Ask about the regulations, or type 'exit' to quit.")

    while True:
        try:
            question = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break
        if question.lower() in {"exit", "quit"}:
            break
        if not question:
            continue

        if _is_greeting(question):
            print(f"\nBot: {answer_question(question, regulations)}")
            continue

        stop_event = threading.Event()
        thinking = threading.Thread(target=_show_thinking, args=(stop_event,))
        thinking.start()
        answer_started = False

        def display_token(token):
            nonlocal answer_started
            if not answer_started:
                stop_event.set()
                thinking.join()
                sys.stdout.write("Bot: ")
                sys.stdout.flush()
                answer_started = True
            sys.stdout.write(token)
            sys.stdout.flush()

        try:
            answer = answer_question(
                question, regulations, on_token=display_token
            )
        except RuntimeError as error:
            if answer_started:
                print(f"\nError: {error}")
            answer = f"Error: {error}"
        finally:
            stop_event.set()
            thinking.join()
        if answer_started:
            print()
        else:
            print(f"Bot: {answer}")


if __name__ == "__main__":
    main()