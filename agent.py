import ast
import json
import operator
import os
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI, OpenAIError

load_dotenv()

client = OpenAI(
    api_key=os.environ["LLM_API_KEY"],
    base_url=os.getenv("LLM_BASE_URL", "https://openrouter.ai/api/v1"),
    timeout=60,
)
MODEL = os.environ["LLM_MODEL"]
NOTES_FILE = Path(__file__).parent / "notes.json"
MAX_STEPS = 6

OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.USub: operator.neg,
}


def calculate(expression: str) -> str:
    """Evaluate basic arithmetic without using eval()."""
    if len(expression) > 100:
        raise ValueError("Expression is too long")

    def walk(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
            return OPERATORS[type(node.op)](walk(node.left), walk(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in OPERATORS:
            return OPERATORS[type(node.op)](walk(node.operand))
        raise ValueError("Unsupported expression")

    return str(walk(ast.parse(expression, mode="eval").body))


def current_time() -> str:
    return datetime.now().astimezone().strftime("%Y-%m-%d %H:%M %Z")


def load_notes() -> list[str]:
    if not NOTES_FILE.exists():
        return []
    return json.loads(NOTES_FILE.read_text(encoding="utf-8"))


def save_note(text: str) -> str:
    notes = load_notes() + [text]
    NOTES_FILE.write_text(json.dumps(notes, ensure_ascii=False, indent=2), encoding="utf-8")
    return "Note saved"


def list_notes() -> str:
    return "\n".join(load_notes()) or "No notes yet"


def tool(name: str, description: str, **params: str) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {
                    key: {"type": "string", "description": value}
                    for key, value in params.items()
                },
                "required": list(params),
            },
        },
    }


FUNCTIONS = {
    "calculate": calculate,
    "current_time": current_time,
    "save_note": save_note,
    "list_notes": list_notes,
}

TOOLS = [
    tool("calculate", "Do arithmetic", expression="e.g. (12 + 3) * 4"),
    tool("current_time", "Get the local date and time"),
    tool("save_note", "Save a note for the user", text="The note"),
    tool("list_notes", "Read all saved notes"),
]


def run_tool(name: str, arguments: str) -> str:
    try:
        return FUNCTIONS[name](**json.loads(arguments or "{}"))
    except Exception as error:
        return f"Tool error: {error}"


def ask(messages: list) -> str:
    for _ in range(MAX_STEPS):
        reply = client.chat.completions.create(
            model=MODEL, messages=messages, tools=TOOLS
        ).choices[0].message
        messages.append(reply.model_dump(exclude_none=True))

        if not reply.tool_calls:
            return reply.content or "(empty answer)"

        for call in reply.tool_calls:
            result = run_tool(call.function.name, call.function.arguments)
            print(f"  [tool] {call.function.name} -> {result}")
            messages.append(
                {"role": "tool", "tool_call_id": call.id, "content": result}
            )

    return "I could not finish within the step limit."


def main():
    messages = [{
        "role": "system",
        "content": "You are a helpful assistant. Use tools when needed. "
                   "Reply in the user's language.",
    }]
    print("AI Agent ready. Type 'exit' to quit.")

    while True:
        user_input = input("You: ").strip()
        if user_input.lower() == "exit":
            break
        if not user_input:
            continue

        checkpoint = len(messages)
        messages.append({"role": "user", "content": user_input})
        try:
            print("Agent:", ask(messages))
        except OpenAIError as error:
            del messages[checkpoint:]
            print("API error:", error)


if __name__ == "__main__":
    main()
