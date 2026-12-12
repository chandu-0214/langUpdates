# Research Studio

Run the supervised multi-agent interface from the project root:

```powershell
streamlit run .\multiAgents\supervisedUI.py
```

Set `GROQ_API_KEY` in your environment or a `.env` file first. The researcher
uses the model's knowledge rather than live web search; verify important facts
and sources independently.

The agents are prompted to produce concise findings and reports, and the
workflow limits each model response to 2,048 tokens to help stay within
Groq's token-per-minute limit. Prompted lengths are not guaranteed. For a
request-too-large error, shorten the topic or split it into smaller tasks;
generated findings can also make later requests too large. Separate requests
can still hit the shared rate limit.