"""Prepare and score paired Inkling baseline responses without remote calls."""

import argparse
import ast
import hashlib
import json
import operator
import re
import unicodedata
from collections import defaultdict
from pathlib import Path


SEEDS = (17, 37, 71)
PRIMARY_DOMAINS = {"math", "composition"}
BASE_REVISION = "b733a3f3232b24bf3f8015d80ca16705d972d40a"
CHAT_REVISION = "5703cc202c340ac1bfcaa761345d5fd4cfc1d21c"
FINAL_LINE = re.compile(r"RESPOSTA\s*:\s*(.+)", re.IGNORECASE)
CODE_BLOCK = re.compile(r"```(?:python)?\s*\n(.*?)\n```", re.DOTALL | re.IGNORECASE)
BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod}
COMPARE = {ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt, ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge}
BUILTINS = {"abs": abs, "len": len, "max": max, "min": min, "sorted": sorted, "sum": sum}


def jsonl(path):
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def unique_index(rows, key):
    indexed = {}
    for row in rows:
        item = key(row)
        if item in indexed:
            raise ValueError(f"Duplicate record: {item}")
        indexed[item] = row
    return indexed


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def normalized(text):
    return unicodedata.normalize("NFC", text).strip()


def safe_int(value):
    if type(value) is not int or abs(value) > 1_000_000:
        raise ValueError("Expected a bounded integer")
    return value


def expression(node, variables):
    """Interpret a bounded subset of Python; generated source is never exec'd."""
    if isinstance(node, ast.Constant):
        return safe_int(node.value)
    if isinstance(node, ast.Name):
        return variables[node.id]
    if isinstance(node, (ast.Tuple, ast.List)) and len(node.elts) <= 16:
        return [safe_int(expression(element, variables)) for element in node.elts]
    if isinstance(node, ast.BinOp) and type(node.op) in BINARY:
        left, right = (safe_int(expression(side, variables)) for side in (node.left, node.right))
        return safe_int(BINARY[type(node.op)](left, right))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        term = safe_int(expression(node.operand, variables))
        return term if isinstance(node.op, ast.UAdd) else -term
    if isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in COMPARE:
        left = safe_int(expression(node.left, variables))
        right = safe_int(expression(node.comparators[0], variables))
        return COMPARE[type(node.ops[0])](left, right)
    if isinstance(node, ast.IfExp):
        condition = expression(node.test, variables)
        return expression(node.body if condition else node.orelse, variables)
    if isinstance(node, ast.Subscript):
        sequence = expression(node.value, variables)
        index = safe_int(expression(node.slice, variables))
        if not isinstance(sequence, list):
            raise ValueError("Only integer sequence indexing is supported")
        return sequence[index]
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in BUILTINS and not node.keywords:
        args = [expression(argument, variables) for argument in node.args]
        return BUILTINS[node.func.id](*args)
    raise ValueError("Unsupported expression")


def parse_function(source, name):
    if len(source) > 2000:
        raise ValueError("Function too long")
    bundled = CODE_BLOCK.fullmatch(source)
    tree = ast.parse(bundled.group(1).strip() if bundled else source)
    if len(list(ast.walk(tree))) > 100 or len(tree.body) != 1:
        raise ValueError("Expected a single small function")
    function = tree.body[0]
    if not isinstance(function, ast.FunctionDef) or function.name != name or function.decorator_list or function.returns:
        raise ValueError("Expected the named function")
    args = function.args
    if args.vararg or args.kwarg or args.defaults or args.kwonlyargs or args.posonlyargs or any(arg.annotation for arg in args.args):
        raise ValueError("Use unannotated positional arguments")
    if len(function.body) != 1 or not isinstance(function.body[0], ast.Return) or function.body[0].value is None:
        raise ValueError("Expected a single return expression")
    return [arg.arg for arg in args.args], function.body[0].value, bundled is None


def score_item(domain, output, gold):
    source = normalized(output)
    if len(source) > 4096:
        return False, False, False
    expected = gold["expected"]
    if domain == "code":
        try:
            names, body, exact_format = parse_function(source, expected)
        except (SyntaxError, ValueError, RecursionError):
            return False, False, False
        try:
            correct = all(
                len(names) == len(values)
                and safe_int(expression(body, dict(zip(names, values)))) == answer
                for values, answer in gold["tests"]
            )
        except (ArithmeticError, KeyError, IndexError, TypeError, ValueError):
            return False, exact_format, True
        return correct, exact_format, True

    if domain == "instructions":
        exact_format = re.sub(r"[A-Za-z]", "X", source) == re.sub(r"[A-Za-z]", "X", expected)
        candidate = source.strip("`").strip()
        marker = FINAL_LINE.fullmatch(candidate)
        if marker:
            candidate = marker.group(1).strip()
        return candidate == expected, exact_format, bool(candidate)

    marker = FINAL_LINE.fullmatch(source.splitlines()[-1]) if source else None
    candidate = normalized(marker.group(1) if marker else source)
    if domain == "math" or expected.isdecimal():
        parsed = re.fullmatch(r"(?:R\$\s*)?([+-]?\d+)(?:[,.]0+)?", candidate)
        exact_integer = re.fullmatch(r"[+-]?[0-9]+", candidate)
        return bool(parsed and int(parsed.group(1)) == int(expected)), bool(marker and exact_integer), bool(parsed)
    if domain == "ptbr":
        parsed = re.fullmatch(r"([A-Da-d])[.)]?", candidate)
        direct_gold = candidate.casefold() == gold["gold_text"].casefold()
        exact_letter = re.fullmatch(r"[A-D]", candidate)
        return bool((parsed and parsed.group(1).upper() == expected) or direct_gold), bool(marker and exact_letter), bool(parsed or direct_gold)
    parsed = re.fullmatch(r"[\w-]+", candidate)
    return bool(parsed and candidate.casefold() == expected.casefold()), bool(marker and parsed), bool(parsed)


def prepare(args):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    chat = args.mode == "chat"
    if bool(tokenizer.chat_template) != chat:
        raise ValueError("Check the tokenizer: Chat needs the official template and Base uses raw completions")
    for item in jsonl(args.prompts):
        if chat:
            prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": item["prompt"]}],
                tokenize=False,
                add_generation_prompt=True,
                reasoning_effort="low",
            )
        else:
            prompt = f"User: {item['prompt']}\n\nAssistant:"
        tokens = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        for seed in SEEDS:
            print(json.dumps({
                "item_id": item["id"], "seed": seed, "prompt": prompt,
                "input_ids": tokens, "prompt_tokens": len(tokens), "max_new_tokens": 384,
                "temperature": 0.7, "top_p": 0.95,
                "model_revision": CHAT_REVISION if chat else BASE_REVISION,
            }, ensure_ascii=False))


def score(args):
    prompts = unique_index(jsonl(args.prompts), lambda row: row["id"])
    gold = unique_index(jsonl(args.gold), lambda row: row["id"])
    responses = unique_index(jsonl(args.responses), lambda row: (row["item_id"], row["seed"]))
    if prompts.keys() != gold.keys():
        raise ValueError("Prompt and gold ID sets differ")
    expected = {(item, seed) for item in prompts for seed in SEEDS}
    if responses.keys() != expected:
        raise ValueError(f"Expected the complete pair grid. Missing: {len(expected - responses.keys())}; extra: {len(responses.keys() - expected)}.")
    item_results = []
    for item_id, seed in sorted(expected):
        domain = prompts[item_id]["domain"]
        correct, format_ok, parseable = score_item(domain, responses[item_id, seed]["output"], gold[item_id])
        item_results.append({"item_id": item_id, "seed": seed, "domain": domain, "correct": correct, "format_ok": format_ok, "parseable": parseable})
    print(json.dumps({
        "prompts_sha256": sha256(args.prompts),
        "gold_sha256": sha256(args.gold),
        "model": args.model,
        "seeds": SEEDS,
        "summary": summary(item_results),
        "items": item_results,
    }, indent=2))


def summary(rows):
    groups = defaultdict(list)
    for row in rows:
        domain = row["domain"]
        groups[domain].append(row)
        groups["all"].append(row)
        if domain in PRIMARY_DOMAINS:
            groups["primary"].append(row)
            groups[f"primary_seed_{row['seed']}"].append(row)
    return {
        group: {"n": len(items), **{key: sum(row[key] for row in items) / len(items) for key in ("correct", "format_ok", "parseable")}}
        for group, items in groups.items()
    }


def compare(args):
    a, b = (json.loads(Path(path).read_text(encoding="utf-8")) for path in (args.a, args.b))
    for key in ("prompts_sha256", "gold_sha256", "seeds"):
        if a[key] != b[key]:
            raise ValueError(f"Cannot pair runs with different {key}")
    left = unique_index(a["items"], lambda row: (row["item_id"], row["seed"]))
    right = unique_index(b["items"], lambda row: (row["item_id"], row["seed"]))
    if left.keys() != right.keys() or any(left[key]["domain"] != right[key]["domain"] for key in left):
        raise ValueError("Cannot pair the item/seed/domain grids")
    print(json.dumps({
        "a": a["model"], "b": b["model"],
        "delta_b_minus_a_percentage_points": {
            group: {metric: round((b["summary"][group][metric] - values[metric]) * 100, 6) for metric in ("correct", "format_ok", "parseable")}
            for group, values in a["summary"].items()
        },
        "a_correct_b_wrong": sum(left[k]["correct"] and not right[k]["correct"] for k in left),
        "a_wrong_b_correct": sum(not left[k]["correct"] and right[k]["correct"] for k in left),
    }, indent=2))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    render = commands.add_parser("prepare")
    render.add_argument("--prompts", required=True)
    render.add_argument("--tokenizer", required=True)
    render.add_argument("--mode", choices=("base", "chat"), required=True)
    render.set_defaults(action=prepare)
    scoring = commands.add_parser("score")
    for field in ("prompts", "gold", "responses", "model"):
        scoring.add_argument("--" + field, required=True)
    scoring.set_defaults(action=score)
    pairing = commands.add_parser("compare")
    pairing.add_argument("--a", required=True)
    pairing.add_argument("--b", required=True)
    pairing.set_defaults(action=compare)
    args = cli.parse_args()
    args.action(args)


if __name__ == "__main__":
    main()
