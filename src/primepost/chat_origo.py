r"""Interactive local CLI chat & tool harness for native Origo (`PrimeLM`) checkpoints.

Lets you chat directly with `Origo v0.1` on Windows/Linux/macOS CPU (or CUDA), inspect live
`<|think_start|>...<|think_end|>` reasoning traces, toggle thinking vs direct mode, and test
real multi-turn tool calling (`calculate`, `notes_search`, `notes_add`, `unit_convert`) with
prefix KV-cache reuse.

Example (Windows):
    py -3.13 gen7/primepost/chat_origo.py ^
      --weights .\weights\origo_v0.1_bf16.pt ^
      --tokenizer .\weights\primetok-d0-64k.json
"""
from __future__ import annotations

import argparse
import ast
import json
import math
import sys
from pathlib import Path
from typing import Any, Mapping

_GEN7_ROOT = Path(__file__).resolve().parents[1]
if str(_GEN7_ROOT) not in sys.path:
    sys.path.insert(0, str(_GEN7_ROOT))

from primepost.serve_origo import (
    OrigoEngine,
    build_origo_prompt_ids,
    parse_origo_completion,
)


# ---------------------------------------------------------------------------
# Built-in safe demo tool suite (mirrors Primordia's AST calculate + notes)
# ---------------------------------------------------------------------------
_SAFE_FUNCS: dict[str, Any] = {
    k: getattr(math, k)
    for k in (
        "pi", "e", "sqrt", "sin", "cos", "tan", "asin", "acos", "atan", "atan2",
        "radians", "degrees", "exp", "log", "log10", "floor", "ceil", "hypot",
    )
}
_SAFE_FUNCS.update(min=min, max=max, abs=abs, round=round, sum=sum, len=len)
_ALLOWED_NODES = (
    ast.Expression, ast.BinOp, ast.UnaryOp, ast.Constant, ast.Name, ast.Load,
    ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow,
    ast.USub, ast.UAdd, ast.Call, ast.Tuple, ast.List,
)


def _safe_calc(expressions: list[str]) -> dict[str, Any]:
    env: dict[str, Any] = {}
    steps: list[dict[str, Any]] = []
    for raw in expressions:
        line = str(raw).strip()
        if not line:
            continue
        var: str | None = None
        expr = line
        if "=" in line and not any(op in line for op in ("==", "!=", "<=", ">=")):
            lhs, rhs = line.split("=", 1)
            lhs = lhs.strip()
            if lhs.isidentifier():
                var, expr = lhs, rhs.strip()
        expr = expr.replace("math.", "")
        try:
            tree = ast.parse(expr, mode="eval")
            for node in ast.walk(tree):
                if not isinstance(node, _ALLOWED_NODES):
                    raise ValueError(f"unsupported syntax {type(node).__name__}")
                if isinstance(node, ast.Call) and not isinstance(node.func, ast.Name):
                    raise ValueError("only direct math function calls allowed")
            val = eval(compile(tree, "<calc>", "eval"), {"__builtins__": {}, **_SAFE_FUNCS, **env}, {})
            if var is not None:
                env[var] = val
            steps.append({"expr": line, "value": val})
        except Exception as e:
            return {"ok": False, "error": str(e), "steps": steps}
    return {"ok": True, "values": env, "steps": steps}


LOCAL_TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "Evaluate exact arithmetic or engineering math expressions (supports assignments like 'a = 12 * 4', sqrt, sin, cos, ceil, floor, pi).",
            "parameters": {
                "type": "object",
                "properties": {
                    "expressions": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of math expressions or 'var = expr' lines.",
                    }
                },
                "required": ["expressions"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "notes_search",
            "description": "Search local session notes by keyword.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "notes_add",
            "description": "Save a timestamped note in the local session store.",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "body": {"type": "string"},
                },
                "required": ["title", "body"],
            },
        },
    },
]


def _execute_local_tool(name: str, args: Mapping[str, Any], notes: list[dict[str, str]]) -> dict[str, Any]:
    if name == "calculate":
        exprs = args.get("expressions")
        if isinstance(exprs, str):
            exprs = [exprs]
        if not isinstance(exprs, list):
            return {"ok": False, "error": "expressions must be a list of strings"}
        return _safe_calc([str(e) for e in exprs])
    if name == "notes_search":
        q = str(args.get("query", "")).strip().lower()
        hits = [n for n in notes if not q or q in n["title"].lower() or q in n["body"].lower()]
        return {"ok": True, "count": len(hits), "notes": hits}
    if name == "notes_add":
        item = {"id": f"note-{len(notes)+1}", "title": str(args.get("title", "")), "body": str(args.get("body", ""))}
        notes.append(item)
        return {"ok": True, "saved": item}
    return {"ok": False, "error": f"unknown tool {name!r}"}


def _run_turn(
    engine: OrigoEngine,
    messages: list[dict[str, Any]],
    *,
    tools_enabled: bool,
    enable_thinking: bool,
    max_tokens: int,
    temperature: float,
    top_p: float,
    rep_penalty: float,
    show_thinking: bool,
    notes: list[dict[str, str]],
    max_tool_rounds: int = 4,
) -> None:
    tools = LOCAL_TOOLS_SCHEMA if tools_enabled else None
    allowed_names = {t["function"]["name"] for t in tools} if tools else None

    for _round in range(max_tool_rounds + 1):
        prompt_ids = build_origo_prompt_ids(
            engine.fast_enc,
            messages,
            tools=tools,
            enable_thinking=enable_thinking,
            max_prompt_len=max(512, engine.max_seq_len - max_tokens),
        )
        res = engine.generate(
            prompt_ids,
            max_new_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            rep_penalty=rep_penalty,
        )
        visible, reasoning, tool_calls = parse_origo_completion(
            res["decoded"],
            allowed_tool_names=allowed_names,
        )

        if reasoning and show_thinking:
            print(f"\n[think]\n{reasoning}\n[/think]", flush=True)

        if tool_calls:
            messages.append({"role": "assistant", "content": visible, "tool_calls": tool_calls})
            for tc in tool_calls:
                fn = tc["function"]
                tname = fn["name"]
                try:
                    targs = json.loads(fn["arguments"])
                except Exception:
                    targs = {}
                print(f"\n[tool -> {tname}({json.dumps(targs, ensure_ascii=False)})]", flush=True)
                out = _execute_local_tool(tname, targs, notes)
                out_json = json.dumps(out, ensure_ascii=False)
                print(f"[tool <- {out_json}]", flush=True)
                messages.append({"role": "tool", "tool_call_id": tc["id"], "name": tname, "content": out_json})
            continue

        if visible:
            print(f"\nOrigo: {visible}", flush=True)
        else:
            print("\nOrigo: (empty response)", flush=True)
        print(
            f"  [{res['completion_tokens']} tok @ {res['decode_tok_s']} tok/s | "
            f"prefill {res['prefill_s']}s ({res['cached_tokens']}/{res['prompt_tokens']} cached)]",
            flush=True,
        )
        messages.append({"role": "assistant", "content": visible})
        return

    print("\n[max tool rounds reached]", flush=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Interactive local chat & tool harness for Origo (PrimeLM).")
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    ap.add_argument("--dtype", default="bf16", choices=("bf16", "fp32", "q8"))
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--temperature", type=float, default=0.3)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--rep-penalty", type=float, default=1.05)
    ap.add_argument("--mode", default="thinking", choices=("thinking", "direct"))
    ap.add_argument("--tools", action="store_true", help="Enable built-in JSON tool-calling schemas (can also toggle with /tools).")
    ap.add_argument("--hide-thinking", action="store_true")
    ap.add_argument("--prompt", default=None, help="Run a single non-interactive prompt and exit.")
    args = ap.parse_args(argv)

    print(f"Loading Origo weights from {args.weights}...", flush=True)
    engine = OrigoEngine(
        args.weights,
        args.tokenizer,
        device=args.device,
        dtype=args.dtype,
        num_threads=args.threads,
    )
    print(f"Ready in {engine.load_seconds}s on {engine.device} (bf16={engine.use_bf16}).", flush=True)

    enable_thinking = args.mode == "thinking"
    tools_enabled = bool(args.tools)
    show_thinking = not args.hide_thinking
    messages: list[dict[str, Any]] = []
    notes: list[dict[str, str]] = [
        {"id": "note-1", "title": "Origo v0.1 release", "body": "1.34B stored / 311M active Sparse MoE trained from scratch on Gen 7 D0."},
    ]

    if args.prompt is not None:
        messages.append({"role": "user", "content": args.prompt})
        _run_turn(
            engine,
            messages,
            tools_enabled=tools_enabled,
            enable_thinking=enable_thinking,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            rep_penalty=args.rep_penalty,
            show_thinking=show_thinking,
            notes=notes,
        )
        return 0

    print(
        f"\nMode: {'thinking' if enable_thinking else 'direct'} | Tools: {'on' if tools_enabled else 'off'}"
        "\nCommands: /think  /direct  /tools  /hide  /reset  /temp <val>  /quit\n",
        flush=True,
    )
    while True:
        try:
            user_in = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            return 0
        if not user_in:
            continue
        if user_in in ("/quit", "/exit"):
            print("Bye.")
            return 0
        if user_in == "/reset":
            messages.clear()
            print("[conversation cleared]")
            continue
        if user_in == "/think":
            enable_thinking = True
            print("[mode: thinking]")
            continue
        if user_in == "/direct":
            enable_thinking = False
            print("[mode: direct]")
            continue
        if user_in == "/tools":
            tools_enabled = not tools_enabled
            print(f"[tools: {'on' if tools_enabled else 'off'}]")
            continue
        if user_in == "/hide":
            show_thinking = not show_thinking
            print(f"[show thinking: {'on' if show_thinking else 'off'}]")
            continue
        if user_in.startswith("/temp "):
            try:
                args.temperature = float(user_in.split(None, 1)[1])
                print(f"[temperature: {args.temperature}]")
            except ValueError:
                print("[usage: /temp 0.3]")
            continue

        messages.append({"role": "user", "content": user_in})
        _run_turn(
            engine,
            messages,
            tools_enabled=tools_enabled,
            enable_thinking=enable_thinking,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            rep_penalty=args.rep_penalty,
            show_thinking=show_thinking,
            notes=notes,
        )


if __name__ == "__main__":
    raise SystemExit(main())
