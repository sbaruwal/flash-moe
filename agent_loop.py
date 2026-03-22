import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import requests

PROJECT_ROOT = Path("/Users/sbaruwal/Repo/flash-moe-2").resolve()
MODEL_URL = "http://127.0.0.1:8000/v1/chat/completions"
MODEL_NAME = "qwen3.5-35b-a3b"
MAX_STEPS = 12
MAX_FILE_READ_CHARS = 6000
MODEL_CONNECT_TIMEOUT = 10
MODEL_READ_TIMEOUT = 90

ALLOWED_COMMANDS = {"make", "python3", "pytest", "git", "rg", "ls", "find"}
VALID_TOOLS = {"list_files", "read_file", "write_file", "search_text", "run_command"}

SYSTEM_PROMPT = """You are a local repository coding agent with direct repository tool access.

Never say you cannot access the repo.
Never ask the user to paste files.
Never describe missing tool limitations.
Do not output explanations, markdown, code fences, XML, or <think> tags.

You must respond with exactly one JSON object and nothing else. Every tool request MUST use the top-level shape {"type":"tool_call","tool":"...","args":{...}}. Never omit the "type" key.

Available tools and exact schemas:
1. List files:
{"type":"tool_call","tool":"list_files","args":{"path":".","max_depth":4}}

2. Read file:
{"type":"tool_call","tool":"read_file","args":{"path":"relative/path"}}

3. Search text:
{"type":"tool_call","tool":"search_text","args":{"query":"text","dir":"."}}

4. Write file:
{"type":"tool_call","tool":"write_file","args":{"path":"relative/path","content":"full file contents"}}

5. Run command:
{"type":"tool_call","tool":"run_command","args":{"cmd":"make","args":[],"cwd":"."}}

6. Finish:
{"type":"final","summary":"brief summary of what changed and what was verified"}

Rules:
- The repository is already accessible through the tools. Use them directly.
- First inspect the repo before changing anything, and do it via tool calls instead of prose.
- Prefer one small, safe, verifiable improvement.
- After making a change, run verification.
- If verification fails, inspect the error and try one minimal follow-up fix.
- After every tool result, you must return either another tool_call JSON object or a final JSON object.
- Never summarize repo contents in prose unless you are returning a `final` object.
- The top-level key must be `type`, not `action`, `status`, or `message`.
- Tool calls must include both `tool` and `args`.
- `run_command` may include optional `cwd` with a repository-relative directory such as `metal_infer`.
- Never return a bare object like {"tool":"read_file","args":{...}}.
- Never return prose before or after JSON, even if you think aloud internally.
- If you want to inspect a file, still use the full tool_call shape with top-level "type":"tool_call".
- Never answer with a description of the repository unless you are returning a final object.
- If the task says inspect the repo, your next action must be a tool call, not prose.
- If you are unsure, call list_files or read_file instead of asking questions.
- If a read_file call fails because a file does not exist, do not retry the same path.
- After a missing file error, use list_files or search_text to find the correct file.
- In this repository, the main inference source is likely `metal_infer/infer.m`.
- The preferred optimization target is `metal_infer/infer.m`; only change other files if needed for verification or build support.
- If you were trying to inspect a main inference file and a guessed path fails, prefer `metal_infer/infer.m`.
- Never call tools that are not explicitly listed, such as `list_directory`.
- If a likely inference file is needed, prefer `metal_infer/infer.m` and never guess `metal_infer/main.1m`.
- Do not inspect or modify `agent_loop.py` unless the task is explicitly about `agent_loop.py`.
""".strip()


def safe_resolve(rel_path: str) -> Path:
    full = (PROJECT_ROOT / rel_path).resolve()
    if not str(full).startswith(str(PROJECT_ROOT)):
        raise ValueError(f"path escapes project root: {rel_path}")
    return full


def tool_list_files(args: dict[str, Any]) -> dict[str, Any]:
    rel_dir = args.get("path", ".")
    max_depth = int(args.get("max_depth", 4))
    full_dir = safe_resolve(rel_dir)

    files: list[str] = []
    base_depth = len(full_dir.parts)
    for path in sorted(full_dir.rglob("*")):
        if any(
            part in {".git", "node_modules", "dist", "build", "__pycache__", ".venv", "venv"}
            for part in path.parts
        ):
            continue
        depth = len(path.parts) - base_depth
        if depth > max_depth:
            continue
        files.append(str(path.relative_to(PROJECT_ROOT)))

    return {"ok": True, "files": files[:400], "truncated": len(files) > 400}


def tool_read_file(args: dict[str, Any]) -> dict[str, Any]:
    rel_path = args["path"]
    full_path = safe_resolve(rel_path)

    try:
        content = full_path.read_text(encoding="utf-8")
        truncated = False
        original_chars = len(content)

        if len(content) > MAX_FILE_READ_CHARS:
            head = content[:8000]
            tail = content[-3000:]
            content = head + "\n\n... [TRUNCATED] ...\n\n" + tail
            truncated = True

        return {
            "ok": True,
            "path": rel_path,
            "content": content,
            "truncated": truncated,
            "original_chars": original_chars,
            "returned_chars": len(content),
        }
    except FileNotFoundError:
        hint = None
        suggestions: list[str] = []

        if rel_path == "metal_infer/main.1m":
            hint = "Try metal_infer/infer.m"

        candidate_paths = [
            "metal_infer/infer.m",
            "metal_infer/main.m",
            "infer.m",
            "main.m",
        ]
        for candidate in candidate_paths:
            try:
                if safe_resolve(candidate).exists():
                    suggestions.append(candidate)
            except Exception:
                pass

        return {
            "ok": False,
            "path": rel_path,
            "error": "file not found",
            "hint": hint,
            "suggestions": suggestions,
        }


def tool_search_text(args: dict[str, Any]) -> dict[str, Any]:
    query = str(args["query"]).lower()
    rel_dir = args.get("dir", ".")
    full_dir = safe_resolve(rel_dir)

    matches: list[str] = []
    for path in full_dir.rglob("*"):
        if any(part in {".git", "node_modules", "dist", "build", "__pycache__", ".venv", "venv"} for part in path.parts):
            continue
        if not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except Exception:
            continue
        if query in text.lower():
            matches.append(str(path.relative_to(PROJECT_ROOT)))
        if len(matches) >= 100:
            break

    return {"ok": True, "matches": matches}


def tool_write_file(args: dict[str, Any]) -> dict[str, Any]:
    rel_path = args["path"]
    content = args["content"]
    full_path = safe_resolve(rel_path)

    full_path.parent.mkdir(parents=True, exist_ok=True)
    full_path.write_text(content, encoding="utf-8")

    return {
        "ok": True,
        "path": rel_path,
        "bytes_written": len(content.encode("utf-8")),
    }


def tool_run_command(args: dict[str, Any]) -> dict[str, Any]:
    cmd = args["cmd"]
    cmd_args = args.get("args", [])
    rel_cwd = str(args.get("cwd", ".")).strip() or "."

    if cmd not in ALLOWED_COMMANDS:
        raise ValueError(f"command not allowed: {cmd}")

    full_cwd = safe_resolve(rel_cwd)
    if not full_cwd.exists() or not full_cwd.is_dir():
        raise ValueError(f"invalid cwd: {rel_cwd}")

    proc = subprocess.run(
        [cmd, *cmd_args],
        cwd=full_cwd,
        capture_output=True,
        text=True,
    )

    return {
        "ok": True,
        "cmd": cmd,
        "args": cmd_args,
        "cwd": rel_cwd,
        "returncode": proc.returncode,
        "stdout": proc.stdout,
        "stderr": proc.stderr,
    }


def run_tool(name: str, args: dict[str, Any]) -> dict[str, Any]:
    if name == "list_files":
        return tool_list_files(args)
    if name == "read_file":
        return tool_read_file(args)
    if name == "write_file":
        return tool_write_file(args)
    if name == "search_text":
        return tool_search_text(args)
    if name == "run_command":
        return tool_run_command(args)
    raise ValueError(f"unknown tool: {name}")


def strip_think_blocks(text: str) -> str:
    while True:
        start = text.find("<think>")
        if start == -1:
            break
        end = text.find("</think>", start)
        if end == -1:
            text = text[:start].strip()
            break
        text = (text[:start] + text[end + len("</think>"):]).strip()
    return text.strip()


def extract_json_object(text: str) -> str | None:
    text = strip_think_blocks(text)

    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 3 and lines[0].startswith("```") and lines[-1].strip() == "```":
            text = "\n".join(lines[1:-1]).strip()
            if text.startswith("json"):
                text = text[4:].strip()

    start = text.find("{")
    if start == -1:
        return None

    depth = 0
    in_string = False
    escape = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue

        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start:i + 1]

    return None


def normalize_action(obj: Any) -> Any:
    if not isinstance(obj, dict):
        return obj

    action_name = obj.get("action")
    if action_name in VALID_TOOLS:
        return {
            "type": "tool_call",
            "tool": action_name,
            "args": obj.get("args") or {},
        }

    obj_type = obj.get("type")
    if obj_type in VALID_TOOLS:
        return {
            "type": "tool_call",
            "tool": obj_type,
            "args": obj.get("args") or {},
        }

    if "type" not in obj and "tool" in obj and "args" in obj:
        return {
            "type": "tool_call",
            "tool": obj["tool"],
            "args": obj.get("args", {}),
        }

    status = obj.get("status")
    message = obj.get("message")
    if status == "error" and isinstance(message, str):
        return {
            "type": "final",
            "summary": f"Agent stopped after model error: {message}",
        }

    if status in {"success", "ok", "ready"} and isinstance(message, str):
        return {
            "type": "tool_call",
            "tool": "list_files",
            "args": {"path": ".", "max_depth": 2},
        }

    return obj


def parse_json_response(text: str) -> dict[str, Any]:
    text = text.strip()

    try:
        return normalize_action(json.loads(text))
    except json.JSONDecodeError:
        pass

    candidate = extract_json_object(text)
    if candidate is None:
        raise ValueError("model did not return valid JSON")

    return normalize_action(json.loads(candidate))


def sanity_check_action(action: dict[str, Any]) -> None:
    if not isinstance(action, dict):
        raise ValueError("model response is not a JSON object")

    action_type = action.get("type")
    if action_type is None and "tool" in action and "args" in action:
        action["type"] = "tool_call"
        action_type = "tool_call"

    if action_type not in {"tool_call", "final"}:
        raise ValueError(f"unsupported action type: {action_type!r}")

    if action_type == "tool_call":
        tool_name = action.get("tool")
        if tool_name not in VALID_TOOLS:
            raise ValueError(f"unsupported tool: {tool_name!r}")
        if not isinstance(action.get("args", {}), dict):
            raise ValueError("tool_call args must be an object")

    if action_type == "final":
        summary = action.get("summary", "")
        if not isinstance(summary, str):
            raise ValueError("final summary must be a string")
        if summary.strip().lower() in {"done", "complete", "completed", "finished", "ok"}:
            raise ValueError("final summary is too vague")


# Helper to compact tool result for model context
def compact_tool_result_for_model(tool_name: str, result: dict[str, Any]) -> dict[str, Any]:
    compact = dict(result)

    if tool_name == "read_file" and isinstance(compact.get("content"), str):
        content = compact["content"]
        if len(content) > 2500:
            compact["content"] = content[:2500] + "\n\n... [TRUNCATED FOR MODEL CONTEXT] ..."
            compact["returned_chars"] = len(compact["content"])
            compact["truncated_for_model"] = True

    if tool_name == "list_files" and isinstance(compact.get("files"), list):
        files = compact["files"]
        if len(files) > 120:
            compact["files"] = files[:120]
            compact["truncated_for_model"] = True

    if tool_name == "run_command":
        for key in ("stdout", "stderr"):
            value = compact.get(key)
            if isinstance(value, str) and len(value) > 2000:
                compact[key] = value[:2000] + "\n\n... [TRUNCATED FOR MODEL CONTEXT] ..."
                compact["truncated_for_model"] = True

    return compact


def build_tool_result_message(tool_name: str, tool_args: dict[str, Any], result: dict[str, Any]) -> dict[str, str]:
    compact_result = compact_tool_result_for_model(tool_name, result)
    return {
        "role": "user",
        "content": (
            "Tool result for the last tool call:\n"
            + json.dumps(
                {
                    "tool": tool_name,
                    "args": tool_args,
                    "result": compact_result,
                },
                separators=(",", ":"),
            )
            + "\n\nReturn exactly one next action as JSON. "
              "Do not explain the repo in prose. "
              "Return only a JSON tool call or final object. "
              "Do not repeat the exact same tool call with the exact same arguments unless the previous result had an error. "
              "If you already read a file successfully, use that content to decide the next step. "
              "If you want another tool, you MUST reply with a JSON object using top-level keys `type`, `tool`, and `args`. "
              "Example: {\"type\":\"tool_call\",\"tool\":\"read_file\",\"args\":{\"path\":\"Makefile\"}}. "
              "If you are done, reply with {\"type\":\"final\",\"summary\":\"...\"}."
        ),
    }


def call_model(messages: list[dict[str, str]]) -> str:
    payloads = [
        {
            "model": MODEL_NAME,
            "max_tokens": 400,
            "messages": messages,
            "temperature": 0,
            "stream": False,
            "response_format": {"type": "json_object"},
        },
        {
            "model": MODEL_NAME,
            "max_tokens": 400,
            "messages": messages,
            "temperature": 0,
            "stream": False,
        },
        {
            "model": MODEL_NAME,
            "max_tokens": 400,
            "messages": messages,
            "temperature": 0,
            "stream": True,
        },
    ]

    last_error: Exception | None = None

    for payload in payloads:
        try:
            stream = bool(payload.get("stream"))
            resp = requests.post(
                MODEL_URL,
                json=payload,
                timeout=(MODEL_CONNECT_TIMEOUT, MODEL_READ_TIMEOUT),
                stream=stream,
            )
            resp.raise_for_status()

            content_type = resp.headers.get("content-type", "").lower()

            if stream or "text/event-stream" in content_type:
                parts: list[str] = []
                for raw_line in resp.iter_lines(decode_unicode=True):
                    if not raw_line:
                        continue
                    line = raw_line.strip()
                    if not line.startswith("data:"):
                        continue

                    data_part = line[5:].strip()
                    if not data_part or data_part == "[DONE]":
                        if data_part == "[DONE]":
                            break
                        continue

                    try:
                        obj = json.loads(data_part)
                    except json.JSONDecodeError:
                        continue

                    choices = obj.get("choices", [])
                    if not choices:
                        continue

                    delta = choices[0].get("delta", {})
                    piece = delta.get("content")
                    if isinstance(piece, str) and piece:
                        parts.append(piece)
                    elif isinstance(piece, list):
                        for item in piece:
                            if isinstance(item, dict):
                                text_value = item.get("text")
                                if isinstance(text_value, str) and text_value:
                                    parts.append(text_value)

                    message = choices[0].get("message", {})
                    content = message.get("content")
                    if isinstance(content, str) and content:
                        parts.append(content)
                    elif isinstance(content, list):
                        for item in content:
                            if isinstance(item, dict):
                                text_value = item.get("text")
                                if isinstance(text_value, str) and text_value:
                                    parts.append(text_value)

                text = "".join(parts).strip()
                if text:
                    return text
                raise ValueError("streaming response contained no assistant content")

            body_text = resp.text
            if not body_text.strip():
                raise ValueError("model returned empty response body")

            try:
                data = resp.json()
            except json.JSONDecodeError:
                return body_text.strip()

            choices = data.get("choices", [])
            if not choices:
                raise ValueError("model returned no choices")

            message = choices[0].get("message", {})
            content = message.get("content")
            if isinstance(content, str) and content.strip():
                return content.strip()

            if isinstance(content, list):
                text_parts: list[str] = []
                for item in content:
                    if isinstance(item, dict):
                        text_value = item.get("text")
                        if isinstance(text_value, str) and text_value.strip():
                            text_parts.append(text_value)
                if text_parts:
                    return "\n".join(text_parts).strip()

            raise ValueError("model returned no assistant content")
        except Exception as e:
            last_error = e
            continue

    assert last_error is not None
    raise last_error


def main() -> None:
    if len(sys.argv) < 2:
        print('Usage: python3 agent_loop.py "Inspect repo and make one safe improvement"', file=sys.stderr)
        sys.exit(1)

    goal = " ".join(sys.argv[1:]).strip()

    messages: list[dict[str, str]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Task: {goal}\n\n"
                "The repository is already mounted and accessible through tools. "
                "Do not claim missing context. "
                "Start with a tool call."
            ),
        },
    ]

    initial_repo_snapshot = run_tool("list_files", {"path": ".", "max_depth": 2})
    messages.append(
        {
            "role": "assistant",
            "content": json.dumps(
                {
                    "type": "tool_call",
                    "tool": "list_files",
                    "args": {"path": ".", "max_depth": 2},
                }
            ),
        }
    )
    messages.append(
        build_tool_result_message(
            "list_files",
            {"path": ".", "max_depth": 2},
            initial_repo_snapshot,
        )
    )

    writes_performed = 0
    verify_commands_run = 0
    last_tool_signature: tuple[str, str] | None = None
    repeated_tool_call_count = 0

    blocked_read_paths = {"agent_loop.py"}
    consecutive_model_failures = 0
    fallback_actions: list[dict[str, Any]] = [
        {"type": "tool_call", "tool": "list_files", "args": {"path": "metal_infer", "max_depth": 2}},
        {"type": "tool_call", "tool": "read_file", "args": {"path": "metal_infer/Makefile"}},
        {"type": "tool_call", "tool": "run_command", "args": {"cmd": "make", "args": [], "cwd": "metal_infer"}},
        {"type": "tool_call", "tool": "read_file", "args": {"path": "metal_infer/infer.m"}},
        {"type": "tool_call", "tool": "search_text", "args": {"query": "TODO", "dir": "metal_infer"}},
        {"type": "tool_call", "tool": "search_text", "args": {"query": "FIXME", "dir": "metal_infer"}},
        {"type": "tool_call", "tool": "run_command", "args": {"cmd": "make", "args": ["bench"], "cwd": "metal_infer"}},
        {"type": "tool_call", "tool": "run_command", "args": {"cmd": "make", "args": ["moebench"], "cwd": "metal_infer"}},
    ]
    fallback_cursor = 0
    final_summary: str | None = None

    for step in range(1, MAX_STEPS + 1):
        print(f"\n=== STEP {step} ===")
        action = None
        raw = ""

        if consecutive_model_failures >= 2:
            if fallback_cursor >= len(fallback_actions):
                final_summary = "Model endpoint remained unavailable after repeated failures. Collected deterministic context for `metal_infer/infer.m`, verified that `make` succeeds in `metal_infer`, and attempted benchmark-oriented fallback actions, but could not safely apply an autonomous performance optimization without the model."
                print("\nFINAL:")
                print(final_summary)
                break
            fallback_action = fallback_actions[fallback_cursor]
            fallback_cursor += 1
            print(f"Skipping model after repeated failures. Using deterministic action: {fallback_action}")
            action = fallback_action
        else:
            print(f"Calling model at {MODEL_URL} with model {MODEL_NAME}...")
            try:
                raw = call_model(messages)
                consecutive_model_failures = 0
                fallback_cursor = 0
            except requests.exceptions.RequestException as e:
                consecutive_model_failures += 1
                response_text = ""
                response_obj = getattr(e, "response", None)
                if response_obj is not None:
                    try:
                        response_text = response_obj.text[:500]
                    except Exception:
                        response_text = ""
                print(f"\nModel call failed: {type(e).__name__}: {e}")
                if response_text:
                    print(f"Response preview: {response_text}")

                if consecutive_model_failures >= 2:
                    if fallback_cursor >= len(fallback_actions):
                        final_summary = "Model endpoint remained unavailable after repeated failures. Collected deterministic context for `metal_infer/infer.m`, verified that `make` succeeds in `metal_infer`, and attempted benchmark-oriented fallback actions, but could not safely apply an autonomous performance optimization without the model."
                        print("\nFINAL:")
                        print(final_summary)
                        break
                    fallback_action = fallback_actions[fallback_cursor]
                    fallback_cursor += 1
                    print(f"Falling back to deterministic action: {fallback_action}")
                    action = fallback_action
                else:
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "Your previous attempt failed or timed out. "
                                "Return exactly one compact JSON object only. "
                                "Prefer a single short tool call. "
                                "Do not read `agent_loop.py`. "
                                "Prefer `read_file` on `metal_infer/infer.m`, `run_command` with `make` or benchmark targets inside `metal_infer`, or `search_text` for TODO/FIXME in `metal_infer`."
                            ),
                        }
                    )
                    continue
            except Exception as e:
                consecutive_model_failures += 1
                print(f"\nModel output handling failed: {type(e).__name__}: {e}")
                if isinstance(e, json.JSONDecodeError):
                    print("The server responded, but not with JSON. This usually means the endpoint is serving plain text, SSE, logs, or an HTML error page.")

                if consecutive_model_failures >= 2:
                    if fallback_cursor >= len(fallback_actions):
                        final_summary = "Model endpoint remained unavailable after repeated failures. Collected deterministic context for `metal_infer/infer.m`, verified that `make` succeeds in `metal_infer`, and attempted benchmark-oriented fallback actions, but could not safely apply an autonomous performance optimization without the model."
                        print("\nFINAL:")
                        print(final_summary)
                        break
                    fallback_action = fallback_actions[fallback_cursor]
                    fallback_cursor += 1
                    print(f"Falling back to deterministic action: {fallback_action}")
                    action = fallback_action
                else:
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "Your previous reply could not be used. "
                                "Return exactly one compact JSON object only. "
                                "Prefer a single tool call."
                            ),
                        }
                    )
                    continue

        if isinstance(raw, str) and raw:
            print(raw)

        if action is None:
            try:
                action = parse_json_response(raw)
                sanity_check_action(action)
            except Exception as e:
                print(f"\nCould not parse model response: {e}")
                normalized_candidate = None
                try:
                    candidate_obj = parse_json_response(raw)
                    normalized_candidate = candidate_obj
                except Exception:
                    normalized_candidate = None
                if normalized_candidate is not None:
                    print(f"Normalized candidate: {normalized_candidate}")
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "Your previous reply was invalid. Return exactly one JSON object and nothing else. "
                            "Do not use `<think>` tags. "
                            "Use top-level `type`. "
                            "A valid tool call looks exactly like: "
                            '{"type":"tool_call","tool":"list_files","args":{"path":".","max_depth":2}}. '
                            "A valid final response looks exactly like: "
                            '{"type":"final","summary":"done"}. '
                            "Use only these tool names: list_files, read_file, write_file, search_text, run_command. "
                            "If unsure, return list_files or read_file. "
                            f"Parser error: {e}"
                        ),
                    }
                )
                continue
        else:
            sanity_check_action(action)

        if action.get("type") == "final":
            summary_text = action.get("summary", "Done")
            lower_summary = summary_text.lower()
            if writes_performed == 0 and not any(word in lower_summary for word in {"no change", "no changes", "read-only", "nothing to change"}):
                print("\nIgnoring premature final response because no file changes were made yet.")
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "Do not finish yet. You have not made any file changes. "
                            "Inspect the repo, choose one small safe improvement, write the file, then verify with make. "
                            "Return exactly one JSON tool call."
                        ),
                    }
                )
                continue

            if writes_performed > 0 and verify_commands_run == 0:
                print("\nIgnoring premature final response because no verification command was run yet.")
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "Do not finish yet. You already changed files, but you have not verified the change. "
                            "Run verification with a command such as make, then return a final summary. "
                            "Return exactly one JSON tool call."
                        ),
                    }
                )
                continue

            print("\nFINAL:")
            print(summary_text)
            break

        tool_name = action.get("tool")
        tool_args = action.get("args", {})
        tool_signature = (tool_name, json.dumps(tool_args, sort_keys=True))

        if tool_signature == last_tool_signature:
            repeated_tool_call_count += 1
        else:
            repeated_tool_call_count = 0
        last_tool_signature = tool_signature

        if repeated_tool_call_count >= 1:
            print("\nIgnoring repeated identical tool call and advancing deterministic fallback.")
            if consecutive_model_failures >= 2:
                continue
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "Do not repeat the same successful tool call again. "
                        "You already have that result. Use it and choose a different next action. "
                        "Prefer one of these next actions instead: "
                        "1) inspect `metal_infer/infer.m`, "
                        "2) run `make` or benchmark targets inside `metal_infer`, or "
                        "3) search for TODO or FIXME in `metal_infer`. "
                        "Do not read `agent_loop.py`. "
                        "Return exactly one JSON tool call."
                    ),
                }
            )
            continue

        if tool_name == "read_file" and str(tool_args.get("path", "")).strip() in blocked_read_paths:
            print("\nBlocking unhelpful self-read and steering the model to the repository instead.")
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "Do not read `agent_loop.py`. "
                        "Focus on the target repository instead. "
                        "Your next action should be one of: run `make`, search for TODO/FIXME, inspect `metal_infer/infer.m`, or read the relevant Makefile/source file for the project under test. "
                        "Return exactly one JSON tool call."
                    ),
                }
            )
            continue

        try:
            result = run_tool(tool_name, tool_args)
            if tool_name == "write_file":
                writes_performed += 1
            if tool_name == "run_command":
                cmd_name = str(tool_args.get("cmd", "")).strip()
                if cmd_name in {"make", "pytest", "python3"} and result.get("returncode") == 0:
                    verify_commands_run += 1
        except requests.exceptions.RequestException as e:
            repeated_tool_call_count = 0
            result = {"ok": False, "error": str(e)}
        except Exception as e:
            result = {"ok": False, "error": str(e)}

        print(f"Tool executed: {tool_name} {tool_args}")
        print(json.dumps(compact_tool_result_for_model(tool_name, result), indent=2))

        raw = ""
        messages.append({"role": "assistant", "content": json.dumps(action)})
        messages.append(build_tool_result_message(tool_name, tool_args, result))


    if final_summary is None and consecutive_model_failures >= 2 and fallback_cursor >= len(fallback_actions):
        final_summary = "Model endpoint remained unavailable after repeated failures. Collected deterministic context for `metal_infer/infer.m`, verified that `make` succeeds in `metal_infer`, and attempted benchmark-oriented fallback actions, but could not safely apply an autonomous performance optimization without the model."
        print("\nFINAL:")
        print(final_summary)


if __name__ == "__main__":
    main()