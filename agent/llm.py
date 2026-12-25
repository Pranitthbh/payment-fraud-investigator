"""Talk to a free AI model running on this computer through Ollama."""
import json
import os
import urllib.request

URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434") + "/api/chat"
MODEL = os.environ.get("AGENT_MODEL", "qwen2.5:7b")


def chat(messages: list[dict], tools: list[dict]) -> tuple[dict, int]:
    """Send the conversation. Returns the model's message and the tokens used."""
    body = {
        "model": MODEL,
        "messages": messages,
        "tools": tools,
        "stream": False,
        "options": {"temperature": 0, "seed": 0, "num_ctx": 8192},
    }
    request = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=180) as response:
        answer = json.load(response)
    tokens = answer.get("prompt_eval_count", 0) + answer.get("eval_count", 0)
    return answer["message"], tokens
