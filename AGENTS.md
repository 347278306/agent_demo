# AGENTS.md

This file provides guidelines for agentic coding agents working in this repository.
Read this file completely before making any change.

---

## Rule Zero — Read before you act

Before modifying any file, you MUST:

1. Read this entire file.
2. Read `README.md` for what the project does.
3. Run `git status` to confirm the working tree state.
4. State your plan in one sentence before writing code.

If the request is ambiguous, ask. Do not guess and implement.

---

## What Not To Do

These are hard rules. Violating them is worse than doing nothing.

- **Never commit directly to `main`.** Always create a branch.
- **Never delete or rewrite existing files** unless the task explicitly requires it. Prefer additive changes.
- **Never modify `config/*.yaml`** without explicit instruction — they hold runtime behavior.
- **Never add a dependency** without checking whether the standard library or an existing dependency already solves it.
- **Never fabricate test results.** If tests do not exist, say so.
- **Never commit secrets.** API keys go in `.env` or environment variables, never in code or config committed to git.
- **Never reformat unrelated code.** Keep diffs focused on the task.
- **Never claim a task is complete** without running the verification command and showing its output.

---

## Project Overview

Python-based RAG (Retrieval Augmented Generation) agent system using LangChain, Chroma vector store, and DashScope (Alibaba) for embeddings and chat models.

## Project Structure

```
agent_demo/
├── agent/tools/        # Agent tools implementation
├── config/             # YAML configuration (agent.yaml, chroma.yaml, prompts.yaml, rag.yaml)
├── data/               # Data files and external data
├── logs/               # Application logs
├── model/              # Model factory (ChatModel, Embeddings)
├── prompts/            # Prompt templates
├── rag/                # RAG service and vector store
└── utils/              # Utility modules
```

---

## Verification Commands

**This project currently has no test suite.** Do not run `pytest` and report it as passing.
When verification is needed, use these instead:

```bash
python -c "import app"                    # Import check — catches syntax and import errors
python rag/rag_service.py                 # Smoke test the RAG service
ruff check .                              # Lint
mypy .                                    # Type check
```

If a task adds new logic, add a test under `tests/` and run it:

```bash
pytest tests/test_file.py::test_function_name
```

State clearly in your final message which verification you actually ran.

---

## Build / Run Commands

```bash
.venv\Scripts\activate                    # Activate venv (Windows)
pip install -r requirements.txt           # Install dependencies
python -m module_name                     # Run any module
python rag/vector_store.py                # Load documents into vector store
streamlit run app.py                      # Launch the UI
```

## Lint / Format / Type

```bash
ruff check .                              # Lint
ruff check --fix .                        # Auto-fix
black .                                   # Format
mypy .                                    # Type check
```

---

## Code Style Guidelines

### Imports

Group in order: stdlib, third-party, local. Use absolute imports.

```python
import os
import hashlib

from langchain_core.documents import Document
from langchain_chroma import Chroma

from model.factory import chat_model
from utils.config_handler import rag_config
```

### Formatting

- 4 spaces indentation
- Max line length: 120
- `snake_case`: variables, functions
- `PascalCase`: classes
- `UPPER_SNAKE_CASE`: constants

### Type Hints

Always use type hints:

```python
def get_file_md5_hex(filepath: str) -> str | None: ...
def listdir_with_allowed_type(path: str, allowed_types: tuple[str]) -> list[str]: ...
```

### Error Handling

- Use try/except for operations that may fail
- Log errors with context and `exc_info=True`
- Re-raise after logging when the caller should handle it

```python
try:
    documents = get_file_document(path)
except Exception as e:
    logger.error(f"[加载知识库]{path}加载失败：{str(e)}", exc_info=True)
    continue
```

### Logging

Use `utils.logger_handler`:

```python
from utils.logger_handler import logger

logger.info(f"[加载知识库]{path}内容加载成功")
logger.error(f"计算文件{filepath}md5失败， {str(e)}", exc_info=True)
```

### Path Handling

Use `utils.path_tool.get_abs_path()`, never hardcode paths:

```python
from utils.path_tool import get_abs_path

external_data_path = get_abs_path(agent_config["external_data_path"])
```

### Configuration

Config lives in `config/*.yaml`, accessed via `utils.config_handler`:

```python
from utils.config_handler import rag_config, chroma_config, agent_config

model_name = rag_config["chat_model_name"]
```

### Agent Tools

Use the LangChain `@tool` decorator:

```python
from langchain_core.tools import tool

@tool(description="工具功能描述")
def tool_name(param: str) -> str:
    """工具的具体说明"""
    return result
```

### Documentation

Docstrings on all public functions and classes. Chinese for user-facing strings, English for code comments. Specify UTF-8 when reading or writing files.

```python
def get_abs_path(relative_path: str) -> str:
    """
    Convert relative path to absolute path.
    :param relative_path: Relative path from project root
    :return: Absolute path
    """
```

---

## Workflow Contract

### Before you start

1. `git status` — confirm clean tree
2. `git switch -c <type>/<short-description>` — create a branch
3. State your plan in one sentence

Branch naming: `feat/`, `fix/`, `docs/`, `refactor/`, `chore/`

### While working

- Change one concern at a time. Do not mix a refactor with a feature.
- If you need to touch more than 5 files, stop and explain why before proceeding.
- If you discover the task requires changing config or deleting files, stop and ask.

### When done

1. Run the verification commands listed above
2. `git add` only the files related to the task
3. Commit with Conventional Commits:

```
feat: add document deduplication by md5
fix: handle empty knowledge base directory
docs: clarify vector store setup
```

Commit body explains **why**, not what.

4. Report back with: what changed, what you verified, what remains uncertain

---

## Communication Contract

- **Report facts, not confidence.** "Tests pass" requires showing the output.
- **Say what you did not do.** If you skipped something, name it.
- **One question at a time.** If you need input, ask the most blocking question first.
- **No silent assumptions.** If you inferred a requirement, state the inference explicitly.

---

## Human Checkpoint Protocol

Stop and ask before:

- Changing `config/*.yaml`
- Adding or removing a dependency in `requirements.txt`
- Deleting any file
- Modifying more than 5 files in one task
- Any operation that calls an external paid API in a loop

For these, present the change and wait for approval.
