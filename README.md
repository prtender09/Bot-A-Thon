# Bot-A-Thon

a bot creation and testing

## R25 Regulations Bot

A command-line assistant that answers questions using the R25 Regulations PDF.
Answers cite the source page(s) from the PDF.

## Requirements

- Python 3.10 or later
- [Ollama](https://ollama.com/) running locally with the `llama3.2:1b` model

## Setup

```powershell
python -m pip install -r requirements.txt
ollama pull llama3.2:1b
python bot.py
```

Ask a question at the prompt, or type `exit` to quit. Keep
`R25_Regulations.pdf` beside `bot.py`.
