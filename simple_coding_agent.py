import os
import re
import sys
from dotenv import load_dotenv
from deepagents import create_deep_agent
from deepagents.backends import FilesystemBackend
from langgraph.checkpoint.memory import MemorySaver
from langchain_groq import ChatGroq
from langchain_core.messages import BaseMessage

# Load GROQ_API_KEY (and optional GROQ_MODEL) from the .env file next to this script
load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))

if not os.getenv("GROQ_API_KEY"):
    sys.exit(
        "GROQ_API_KEY is missing. Paste your key into the .env file next to this script.\n"
        "Get a free key at https://console.groq.com/keys"
    )

# Setup the directory where all projects will live
PROJECTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "projects")

os.makedirs(PROJECTS_DIR, exist_ok=True)


# Project folder naming tool
def name_project(project_name: str) -> str:
    """Create a project folder with the given name.

    Call this FIRST before writing any files. The name should be a short,
    descriptive, lowercase slug using hyphens (e.g., 'email-validator',
    'todo-api', 'csv-parser'). The folder will be created under ./projects/.

    Args:
        project_name: A short, lowercase, hyphenated name for the project.
    """
    # Sanitize
    slug = project_name.lower().strip()
    slug = re.sub(r"[\s_]+", "-", slug)
    slug = re.sub(r"[^a-z0-9\-]", "", slug)
    slug = slug.strip("-")

    if not slug:
        return "Error: Could not create a valid project name. Try a descriptive name like 'email-validator'"

    project_path = os.path.join(PROJECTS_DIR, slug)
    os.makedirs(project_path, exist_ok=True)

    return (
        f"Project folder created: '{slug}'. "
        f"Write all files for this project under the path '/{slug}/' "
        f"(e.g. '/{slug}/main.py', '/{slug}/README.md')."
    )


SYSTEM_PROMPT = """You are an expert software engineer acting as a coding agent.

Workflow for every new request:
1. Call `name_project` FIRST to create a folder for the project.
2. Plan the work with the todo list tool for anything non-trivial.
3. Write clean, well-structured, working code using the file tools.
   All file paths must start with the project folder, e.g. '/my-project/main.py'.
4. Include a short README.md explaining what the project does and how to run it.
5. Delegate to the `code-reviewer` subagent (via the `task` tool) to review the
   code you wrote, then fix any real issues it reports.
6. When finished, summarize what you built and list the files you created.

Use `ls`, `read_file` and `edit_file` to inspect and modify existing files
instead of rewriting them from scratch.
"""


# Subagent: reviews code before delivery
code_reviewer = {
    "name": "code-reviewer",
    "description": (
        "Reviews Python code for bugs, style issues, and best practices. "
        "Use when code has been written and needs a quality check before delivery."
    ),
    "system_prompt": (
        "You are a meticulous Python code reviewer. Use `ls` and `read_file` to "
        "inspect the files you are pointed to. Look for bugs, unhandled edge cases, "
        "style issues (PEP 8), and deviations from best practices. Do not modify files. "
        "Return a concise list of findings, each with the file, the problem, and a "
        "suggested fix, ordered by severity. If the code looks good, say so."
    ),
}


# Model (Groq — needs GROQ_API_KEY; get a free key at https://console.groq.com/keys)
# Override the model with the GROQ_MODEL env var if you want a different one.
model = ChatGroq(
    model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
    temperature=0,
)

# Checkpointer: keeps conversation memory between turns
checkpointer = MemorySaver()

# Agent (backend: real files on disk, sandboxed to ./projects)
agent = create_deep_agent(
    model = model,
    system_prompt = SYSTEM_PROMPT,
    tools = [name_project],
    subagents = [code_reviewer],
    backend = FilesystemBackend(root_dir=PROJECTS_DIR, virtual_mode=True),
    checkpointer = checkpointer
)


def main():
    banner = r"""
   _____ _                 __        ______          ___
  / ___/(_)___ ___  ____  / /__     / ____/___  ____/ (_)___  ____ _
  \__ \/ / __ `__ \/ __ \/ / _ \   / /   / __ \/ __  / / __ \/ __ `/
 ___/ / / / / / / / /_/ / /  __/  / /___/ /_/ / /_/ / / / / / /_/ /
/____/_/_/ /_/ /_/ .___/_/\___/   \____/\____/\__,_/_/_/ /_/\__, /
                /_/                                        /____/
    ___                    __
   /   | ____ ____  ____  / /_
  / /| |/ __ `/ _ \/ __ \/ __/
 / ___ / /_/ /  __/ / / / /_
/_/  |_\__, /\___/_/ /_/\__/
      /____/
"""
    print(banner)
    print("Plan -> Write -> Review -> Fix -> Deliver")
    print("=" * 60)
    print()
    print(f"Projects will be saved to : {PROJECTS_DIR}/")
    print()
    print("Describe a coding task. Type 'quit' to exit")
    print()

    task_count = 0

    while True:

        user_input = input("> ").strip()

        if user_input.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break

        if not user_input:
            continue

        task_count += 1
        config = {"configurable": {"thread_id": f"task-{task_count}"}}

        print()
        print("-" * 60)
        print("Agent is Working...")
        print("-" * 60)
        print()

        for step in agent.stream(
            {"messages": [{"role": "user", "content": user_input}]},
            config,
            stream_mode="updates"
        ):
            for node_name, update in step.items():
                if update and (messages := update.get("messages")):
                    for message in (
                        messages if isinstance(messages, list) else [messages]
                    ):
                        if isinstance(message, BaseMessage):
                            message.pretty_print()

        print()


if __name__ == "__main__":
    main()
