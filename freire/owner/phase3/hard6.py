"""Independent arithmetic oracles and data isolation for the Hard-6 pilot."""

from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
from math import comb
import random
import re
import unicodedata


SOURCE_HASH = "697a055ae3e55dbf0088718f8c08f5437a6a5a20f39647d09cab9924c32bf596"
FAMILIES = (
    "ov1212_math_crt_interval_sum", "ov1212_math_bounded_compositions",
    "ov1212c_math_ptbr_lattice_obstacle", "ov1212c_math_ptbr_divisibility_pie",
)
BOX = re.compile(r"\\boxed\{\s*([+-]?(?:[0-9]+|[0-9]{1,3}(?:[, .][0-9]{3})+))\s*\}")
WITNESS = re.compile(r"(?im)^\s*(?:\*\*)?TESTEMUNHA\s*:\s*\[\s*([+-]?\d+(?:\s*,\s*[+-]?\d+)*)\s*\]")


@dataclass(frozen=True)
class Solution:
    answer: int
    witness: tuple[int, ...]
    labels: str
    method: str


def solve(family, prompt):
    if family == FAMILIES[0]:
        pattern = r"intervalo \[\s*(-?\d+)\s*,\s*(-?\d+)\s*\] tais que x ≡ (\d+) \(mod (\d+)\) e x ≡ (\d+) \(mod (\d+)\)"
        if (match := re.search(pattern, prompt)) is None:
            return None
        lo, hi, a, m, b, n = map(int, match.groups())
        if not (0 < m and 0 < n and 0 <= hi - lo <= 20000):
            return None
        xs = [x for x in range(lo, hi + 1) if x % m == a and x % n == b]
        return Solution(sum(xs), (len(xs), xs[0] if xs else 0), "count of valid integers, first valid integer (0 if none)", "Check both residues in the entire inclusive interval, then sum the integers that meet both congruences.")
    if family == FAMILIES[1]:
        pattern = r"x₁ \+ x₂ \+ x₃ = (\d+) with 0 ≤ x₁ ≤ (\d+), 0 ≤ x₂ ≤ (\d+), and 0 ≤ x₃ ≤ (\d+)"
        if (match := re.search(pattern, prompt)) is None:
            return None
        total, a, b, c = map(int, match.groups())
        if max(total, a, b, c) > 100:
            return None
        counts = [sum(0 <= total - x - y <= c for y in range(b + 1)) for x in range(a + 1)]
        return Solution(sum(counts), (counts[0], counts[a]), f"valid pair count when x₁=0, valid pair count when x₁={a}", "Fix x₁, count pairs satisfying x₂+x₃=total−x₁ and both bounds, then sum those counts.")
    if family == FAMILIES[2]:
        pattern = r"deve chegar ao ponto \((\d+),\s*(\d+)\).*?interseção \((\d+),\s*(\d+)\) está bloqueada"
        if (match := re.search(pattern, prompt, flags=re.DOTALL)) is None:
            return None
        x, y, bx, by = map(int, match.groups())
        if not (0 <= bx <= x <= 30 and 0 <= by <= y <= 30):
            return None
        total = comb(x + y, x)
        blocked = comb(bx + by, bx) * comb(x + y - bx - by, x - bx)
        return Solution(total - blocked, (total, blocked), "total unrestricted paths, paths through the obstacle", "Conte todos os caminhos e subtraia o produto das contagens dos dois trechos que passam pela interseção bloqueada.")
    if family == FAMILIES[3]:
        pattern = r"intervalo de 1 até (\d+) \(inclusive\) são divisíveis por (\d+) OU por (\d+), mas NÃO são divisíveis por (\d+)"
        if (match := re.search(pattern, prompt)) is None:
            return None
        limit, a, b, banned = map(int, match.groups())
        if not (0 < limit <= 20000 and all(i > 0 for i in (a, b, banned))):
            return None
        allowed_a = {n for n in range(a, limit + 1, a) if n % banned}
        allowed_b = {n for n in range(b, limit + 1, b) if n % banned}
        return Solution(len(allowed_a | allowed_b), (len(allowed_a), len(allowed_b), len(allowed_a & allowed_b)), "múltiplos válidos do primeiro divisor, do segundo divisor e de ambos", "Exclua múltiplos do divisor proibido de cada conjunto e aplique inclusão-exclusão à união.")
    return None


def words(text):
    return re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold())


def signature(text):
    tokens = words(text)
    stem = [re.sub(r"\d+", "0", token) for token in tokens]
    return {
        "exact": hashlib.sha256(" ".join(tokens).encode()).hexdigest(),
        "stem": hashlib.sha256(" ".join(stem).encode()).hexdigest(),
        "trigrams": sorted({hashlib.sha256(" ".join(stem[i:i + 3]).encode()).hexdigest()[:20] for i in range(len(stem) - 2)}),
    }


def overlaps(text, exclusions):
    candidate = signature(text)
    tris = set(candidate["trigrams"])
    for item in exclusions:
        prior = set(item["trigrams"])
        if candidate["exact"] == item["exact"] or candidate["stem"] == item["stem"]:
            return True
        if len(tris & prior) >= 12 and len(tris & prior) / len(tris | prior) >= 0.50:
            return True
    return False


def boxed(answer):
    vals = BOX.findall(answer)
    return int(re.sub(r"[, .]", "", vals[-1])) if vals else None


def label(task):
    return f'TESTEMUNHA: {list(task["witness"])}\n\\boxed{{{task["answer"]}}}'


def verified(task, answer):
    result = boxed(answer)
    match = WITNESS.search(answer.replace("**", ""))
    witness = tuple(map(int,match[1].split(","))) if match else None
    if result != task["answer"]:
        return False, "wrong_final" if result is not None else "missing_final"
    if witness != tuple(task["witness"]):
        return False, "wrong_witness" if witness is not None else "missing_witness"
    return True, "verified"


def select(source, exclusions):
    with source.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SOURCE_HASH:
            raise ValueError("Hard-6 revision changed")
    groups = defaultdict(list)
    seen = set()
    counts = defaultdict(int)
    with source.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            family = row["template_family_id"]
            if family not in FAMILIES or row["distillation_status"] != "verified_api_distillable":
                continue
            counts["eligible_family_rows"] += 1
            user, reference = row["messages"]
            original = user["content"]
            exact = signature(original)["exact"]
            oracle = solve(family, original)
            if oracle is None or boxed(reference["content"]) != oracle.answer:
                counts["oracle_or_reference_mismatch"] += 1
                continue
            if exact in seen or overlaps(original, exclusions):
                counts["overlap_or_duplicate"] += 1
                continue
            seen.add(exact)
            question = original.split("\n")[0]
            if family == FAMILIES[2]:
                question = original.rsplit("\n", 1)[0]
            prompt = (
                f"{question}\nResolva e entregue exatamente duas linhas. "
                f"Na primeira escreva TESTEMUNHA: [{oracle.labels}]. "
                "Na segunda escreva a resposta numérica em \\boxed{...}."
            )
            groups[family].append({
                "id": row["task_id"], "family": family, "prompt": prompt, "source_prompt_sha256": exact,
                "teacher": row["teacher"], "provider": row["provider_used"],
                "answer": oracle.answer, "witness": list(oracle.witness), "method": oracle.method,
            })
    rng = random.Random(20261213)
    result = {"initial": [], "iteration": [], "control": [], "counts": dict(counts), "passed_per_family": {}}
    for family in FAMILIES:
        tasks = sorted(groups[family], key=lambda row: row["id"])
        rng.shuffle(tasks)
        result["passed_per_family"][family] = len(tasks)
        if len(tasks) < 9:
            continue
        initial = min(12, 1 + len(tasks) // 2)
        iteration = min(6, (len(tasks) - initial) // 2)
        result["initial"].extend(tasks[:initial])
        result["iteration"].extend(tasks[initial:initial + iteration])
        result["control"].extend(tasks[initial + iteration:])
    if len(result["initial"]) < 24 or len(result["iteration"]) < 8 or len(result["control"]) < 8:
        raise ValueError(f"Insufficient verified train/iteration/control cohorts: {result['passed_per_family']}")
    return result
