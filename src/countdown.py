"""Countdown arithmetic environment modeled after score-centering/envs/countdown.py."""
from __future__ import annotations

import ast
import itertools
import random
import re
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction

OPERATIONS: tuple[str, ...] = ("+", "-", "*", "/")
SYSTEM_PROMPT = (
    "You are a helpful assistant. You first think about the reasoning process "
    "in the mind and then provide the user with the answer."
)
_ALLOWED_EXPR = re.compile(r"^[\d\s+\-*/().]+$")


@dataclass(frozen=True)
class CountdownProblem:
    """Single solvable Countdown arithmetic instance."""

    numbers: list[int]
    target: int
    solution: str


def _build_random_expr(
    rng: random.Random,
    numbers: list[int],
    operations: tuple[str, ...],
) -> tuple[Fraction, str]:
    """Combine numbers pairwise in random order to form a rational expression."""
    items: list[tuple[Fraction, str]] = [(Fraction(n), str(n)) for n in numbers]
    while len(items) > 1:
        i, j = rng.sample(range(len(items)), 2)
        av, ae = items[i]
        bv, be = items[j]
        op = rng.choice(operations)
        if op == "/" and bv == 0:
            op = "+"
        if op == "+":
            val = av + bv
        elif op == "-":
            val = av - bv
        elif op == "*":
            val = av * bv
        else:
            val = av / bv
        items = [items[k] for k in range(len(items)) if k not in (i, j)]
        items.append((val, f"({ae} {op} {be})"))
    return items[0]


def generate_problem(
    rng: random.Random,
    num_operands: int = 3,
    min_number: int = 1,
    max_number: int = 25,
    max_target: int = 200,
    max_tries: int = 200,
) -> CountdownProblem:
    """Generate one solvable Countdown problem with an integer target in range."""
    for _ in range(max_tries):
        numbers = [rng.randint(min_number, max_number) for _ in range(num_operands)]
        val, expr = _build_random_expr(rng, numbers, OPERATIONS)
        if val.denominator == 1 and 1 <= int(val) <= max_target:
            cleaned = expr[1:-1] if expr.startswith("(") and expr.endswith(")") else expr
            return CountdownProblem(numbers=numbers, target=int(val), solution=cleaned)
    raise RuntimeError("Failed to sample a valid Countdown instance within max_tries.")


def build_dataset(
    size: int,
    seed: int = 0,
    num_operands: int = 3,
    min_number: int = 1,
    max_number: int = 25,
    max_target: int = 200,
    exclude_sigs: set[tuple[tuple[int, ...], int]] | None = None,
) -> list[CountdownProblem]:
    """Create a deterministic list of Countdown problems."""
    rng = random.Random(seed)
    problems = []
    excluded = exclude_sigs or set()
    if size == 0:
        return problems
    for _ in range(max(1000, size * 100)):
        if len(problems) == size:
            return problems
        problem = generate_problem(
            rng,
            num_operands=num_operands,
            min_number=min_number,
            max_number=max_number,
            max_target=max_target,
        )
        if (tuple(sorted(problem.numbers)), problem.target) not in excluded:
            problems.append(problem)
            if len(problems) == size:
                return problems
    raise RuntimeError(f"Could not generate {size} problems outside the excluded evaluation set")


def format_messages(problem: CountdownProblem, calc_tool: bool = False) -> list[dict[str, str]]:
    """Build chat messages matching the paper's Countdown prompt template."""
    instruction = (
        f"Using the numbers {problem.numbers}, create an equation that equals "
        f"{problem.target}. You can use basic arithmetic operations (+, -, *, /) "
        "and each number can only be used once. Show your work briefly in "
        "<think> </think> tags, and return the final answer in "
        "<answer> </answer> tags, for example <answer> (1 + 2) * 3 </answer>."
    )
    if calc_tool:
        instruction += (
            " You have a calculator tool: write <calc>expression</calc> inside <think> "
            "to compute any arithmetic step and the exact result will appear immediately as "
            "<out>result</out>, for example <calc>17 - 10</calc><out>7</out>."
        )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": instruction},
    ]


def _normalize_expr(raw: str) -> str:
    """Normalize Unicode math symbols and strip optional '= target' clauses."""
    expr = (
        raw.strip()
        .replace("×", "*")
        .replace("✕", "*")
        .replace("÷", "/")
        .replace("−", "-")
        .replace("–", "-")
        .replace("（", "(")
        .replace("）", ")")
    )
    if "=" in expr:
        parts = [p.strip() for p in expr.split("=") if p.strip()]
        # Pick the side containing the most numbers (typically the LHS arithmetic expression).
        if parts:
            expr = max(parts, key=lambda p: len(re.findall(r"\d+", p)))
    return expr


def extract_answer(text: str) -> str | None:
    """Return the normalized expression inside the last <answer>...</answer> tag."""
    matches = re.findall(r"<answer>(.*?)</answer>", text, re.DOTALL)
    if not matches:
        return None
    return _normalize_expr(matches[-1])


def compute_reward(completion: str, problem: CountdownProblem) -> float:
    """Return 1.0 iff <answer> is a valid arithmetic expression evaluating to target."""
    expr = extract_answer(completion)
    if expr is None or not _ALLOWED_EXPR.match(expr) or "**" in expr or "//" in expr:
        return 0.0
    try:
        tree = ast.parse(expr, mode="eval")
        used_numbers = Counter(
            node.value for node in ast.walk(tree)
            if isinstance(node, ast.Constant) and type(node.value) is int
        )
        if used_numbers != Counter(problem.numbers):
            return 0.0
        value = _eval_frac_ast(tree.body)
    except (SyntaxError, ValueError, TypeError, ZeroDivisionError, OverflowError):
        return 0.0
    return 1.0 if value == problem.target else 0.0


def _solve_exact_with_ops(
    numbers: list[int],
    target: int,
    ops: tuple[str, ...],
) -> str | None:
    """Exhaustively search binary arithmetic trees with Fraction exactness."""
    items: list[tuple[Fraction, str]] = [(Fraction(n), str(n)) for n in numbers]

    def _dfs(pool: list[tuple[Fraction, str]]) -> str | None:
        if len(pool) == 1:
            return pool[0][1] if pool[0][0] == target else None
        for i in range(len(pool)):
            for j in range(len(pool)):
                if i == j:
                    continue
                av, ae = pool[i]
                bv, be = pool[j]
                rest = [pool[k] for k in range(len(pool)) if k not in (i, j)]
                for op in ops:
                    if op == "+":
                        val = av + bv
                    elif op == "-":
                        val = av - bv
                    elif op == "*":
                        val = av * bv
                    else:
                        if bv == 0:
                            continue
                        val = av / bv
                    expr = f"({ae} {op} {be})" if len(pool) < len(items) else f"{ae} {op} {be}"
                    found = _dfs(rest + [(val, expr)])
                    if found is not None:
                        return found
        return None

    return _dfs(items)


def requires_muldiv(problem: CountdownProblem) -> bool:
    """Return True iff target cannot be formed from problem.numbers using only + and -."""
    return _solve_exact_with_ops(problem.numbers, problem.target, ("+", "-")) is None


def solve_countdown_structured(problem: CountdownProblem) -> str | None:
    """Return a clean exact Countdown expression using +, -, *, / if solvable."""
    return _solve_exact_with_ops(problem.numbers, problem.target, OPERATIONS)


def _eval_frac_ast(node: ast.AST) -> Fraction:
    """Safely evaluate a basic binary arithmetic AST in exact rational arithmetic."""
    if isinstance(node, ast.Expression):
        return _eval_frac_ast(node.body)
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return Fraction(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _eval_frac_ast(node.operand)
        return value if isinstance(node.op, ast.UAdd) else -value
    if isinstance(node, ast.BinOp):
        lv = _eval_frac_ast(node.left)
        rv = _eval_frac_ast(node.right)
        if isinstance(node.op, ast.Add):
            return lv + rv
        if isinstance(node.op, ast.Sub):
            return lv - rv
        if isinstance(node.op, ast.Mult):
            return lv * rv
        if isinstance(node.op, ast.Div):
            return lv / rv
    raise ValueError("Unsupported AST node in Countdown expression")


def _fmt_frac(val: Fraction) -> str:
    return str(val.numerator) if val.denominator == 1 else f"{val.numerator}/{val.denominator}"


def _op_symbol(op: ast.operator) -> str:
    if isinstance(op, ast.Add):
        return "+"
    if isinstance(op, ast.Sub):
        return "-"
    if isinstance(op, ast.Mult):
        return "*"
    return "/"


def solve_no_parens(numbers: list[int], target: int) -> str | None:
    """Return an unparenthesized flat Countdown expression solving target if one exists."""
    n = len(numbers)
    for perm in set(itertools.permutations(numbers)):
        for ops_seq in itertools.product(OPERATIONS, repeat=n - 1):
            parts = [str(perm[0])]
            for op, num in zip(ops_seq, perm[1:]):
                parts.append(f"{op} {num}")
            expr = " ".join(parts)
            try:
                if _eval_frac_ast(ast.parse(expr, mode="eval").body) == target:
                    return expr
            except ZeroDivisionError:
                continue
    return None


def requires_parens(problem: CountdownProblem) -> bool:
    """Return True iff target cannot be formed without operator-precedence parentheses."""
    return solve_no_parens(problem.numbers, problem.target) is None


def classify_problem_skill(problem: CountdownProblem) -> str:
    """Classify a problem into one of 5 mutually-exclusive operator/parens skill strata."""
    if _solve_exact_with_ops(problem.numbers, problem.target, ("+", "-")) is not None:
        return "addsub"
    has_asm = _solve_exact_with_ops(problem.numbers, problem.target, ("+", "-", "*")) is not None
    has_asd = _solve_exact_with_ops(problem.numbers, problem.target, ("+", "-", "/")) is not None
    flat = solve_no_parens(problem.numbers, problem.target) is not None
    need_div = not has_asm
    need_mul = not has_asd
    use_div = need_div or (not need_mul and "/" in problem.solution)
    return ("div_" if use_div else "mul_") + ("flat" if flat else "parens")


SKILL_STRATA: tuple[str, ...] = (
    "addsub",
    "mul_flat",
    "div_flat",
    "mul_parens",
    "div_parens",
)

BALANCED_SKILL_CYCLE: tuple[str, ...] = (
    "addsub",
    "mul_flat",
    "addsub",
    "div_parens",
    "addsub",
    "div_flat",
    "addsub",
    "mul_parens",
)


def minimal_parens_expr(expr: str) -> str:
    """Strip mathematically redundant parentheses while preserving exact evaluation order."""
    try:
        return ast.unparse(ast.parse(expr, mode="eval").body)
    except SyntaxError:
        return expr


def build_balanced_dataset(
    size: int,
    seed: int = 0,
    num_operands: int = 3,
    min_number: int = 1,
    max_number: int = 25,
    max_target: int = 200,
    exclude_sigs: set[tuple[tuple[int, ...], int]] | None = None,
) -> list[CountdownProblem]:
    """Build a deterministic dataset balanced across add/sub, mul/div, and essential parens."""
    quotas: dict[str, int] = {k: 0 for k in ("addsub", "mul_flat", "div_flat", "mul_parens", "div_parens")}
    for idx in range(size):
        quotas[BALANCED_SKILL_CYCLE[idx % len(BALANCED_SKILL_CYCLE)]] += 1

    rng = random.Random(seed)
    pools: dict[str, list[CountdownProblem]] = {k: [] for k in quotas}
    seen_keys: set[tuple[tuple[int, ...], int]] = set(exclude_sigs) if exclude_sigs else set()
    max_draws = max(50000, size * 120)

    for _ in range(max_draws):
        if all(len(pools[k]) >= quotas[k] for k in quotas):
            break
        prob = generate_problem(
            rng,
            num_operands=num_operands,
            min_number=min_number,
            max_number=max_number,
            max_target=max_target,
        )
        skill = classify_problem_skill(prob)
        if len(pools[skill]) >= quotas[skill]:
            continue
        sig = (tuple(sorted(prob.numbers)), prob.target)
        if sig in seen_keys:
            continue
        seen_keys.add(sig)
        pools[skill].append(prob)

    for skill, target_cnt in quotas.items():
        if len(pools[skill]) < target_cnt:
            raise RuntimeError(f"Only collected {len(pools[skill])}/{target_cnt} balanced problems for {skill!r}.")

    cursors: dict[str, int] = {k: 0 for k in quotas}
    ordered: list[CountdownProblem] = []
    for idx in range(size):
        skill = BALANCED_SKILL_CYCLE[idx % len(BALANCED_SKILL_CYCLE)]
        ordered.append(pools[skill][cursors[skill]])
        cursors[skill] += 1
    return ordered


def build_uniform_skill_dataset(
    per_skill: int,
    seed: int = 3000,
    num_operands: int = 3,
    min_number: int = 1,
    max_number: int = 25,
    max_target: int = 200,
    exclude_sigs: set[tuple[tuple[int, ...], int]] | None = None,
) -> list[CountdownProblem]:
    """Build a deterministic dataset with exactly ``per_skill`` problems per skill stratum."""
    rng = random.Random(seed)
    pools: dict[str, list[CountdownProblem]] = {k: [] for k in SKILL_STRATA}
    seen_keys: set[tuple[tuple[int, ...], int]] = set(exclude_sigs) if exclude_sigs else set()
    max_draws = max(60000, per_skill * len(SKILL_STRATA) * 200)

    for _ in range(max_draws):
        if all(len(pools[k]) >= per_skill for k in SKILL_STRATA):
            break
        prob = generate_problem(
            rng,
            num_operands=num_operands,
            min_number=min_number,
            max_number=max_number,
            max_target=max_target,
        )
        skill = classify_problem_skill(prob)
        if len(pools[skill]) >= per_skill:
            continue
        sig = (tuple(sorted(prob.numbers)), prob.target)
        if sig in seen_keys:
            continue
        seen_keys.add(sig)
        pools[skill].append(prob)

    for skill in SKILL_STRATA:
        if len(pools[skill]) < per_skill:
            raise RuntimeError(f"Only collected {len(pools[skill])}/{per_skill} uniform problems for {skill!r}.")

    ordered: list[CountdownProblem] = []
    for idx in range(per_skill):
        for skill in SKILL_STRATA:
            ordered.append(pools[skill][idx])
    return ordered


def build_uniform_dataset(
    size: int,
    seed: int = 9001,
    num_operands: int = 3,
    min_number: int = 1,
    max_number: int = 25,
    max_target: int = 200,
    exclude_sigs: set[tuple[tuple[int, ...], int]] | None = None,
) -> list[CountdownProblem]:
    """Build a deterministic dataset of exact ``size`` distributed uniformly across SKILL_STRATA.

    Each of the K=5 buckets receives ``size // K`` (plus +1 for the first ``size % K`` buckets),
    with strict canonical-signature uniqueness inside the dataset and zero overlap with ``exclude_sigs``.
    """
    if size <= 0:
        return []
    k = len(SKILL_STRATA)
    q, r = divmod(int(size), k)
    quotas = {skill: q + (1 if i < r else 0) for i, skill in enumerate(SKILL_STRATA)}
    rng = random.Random(seed)
    pools: dict[str, list[CountdownProblem]] = {s: [] for s in SKILL_STRATA}
    seen_keys: set[tuple[tuple[int, ...], int]] = set(exclude_sigs) if exclude_sigs else set()
    max_draws = max(80000, int(size) * 250)

    for _ in range(max_draws):
        if all(len(pools[s]) >= quotas[s] for s in SKILL_STRATA):
            break
        prob = generate_problem(
            rng,
            num_operands=num_operands,
            min_number=min_number,
            max_number=max_number,
            max_target=max_target,
        )
        skill = classify_problem_skill(prob)
        if len(pools[skill]) >= quotas[skill]:
            continue
        sig = (tuple(sorted(prob.numbers)), prob.target)
        if sig in seen_keys:
            continue
        seen_keys.add(sig)
        pools[skill].append(prob)

    for skill in SKILL_STRATA:
        if len(pools[skill]) < quotas[skill]:
            raise RuntimeError(
                f"Only collected {len(pools[skill])}/{quotas[skill]} uniform problems for {skill!r}."
            )

    cursors = {s: 0 for s in SKILL_STRATA}
    ordered: list[CountdownProblem] = []
    for idx in range(int(size)):
        skill = SKILL_STRATA[idx % k]
        ordered.append(pools[skill][cursors[skill]])
        cursors[skill] += 1
    return ordered


def build_causal_mitm_trace(problem: CountdownProblem) -> str:
    """Build a 100% causal (zero-hindsight) meet-in-the-middle search trace for 3-operand Countdown.

    Depends strictly on ``(problem.numbers, problem.target)`` without inspecting ``problem.solution``.
    For each unordered pair (u, v) and remaining pivot w, lists the exact backward target values
    needed from (u, v) to combine with w into ``target``, then evaluates (u+v, u-v, u*v, u/v)
    and stops immediately on the first exact match.
    """
    if len(problem.numbers) != 3:
        return build_sft_demonstration(problem, backward_style=False)
    a, b, c = sorted(problem.numbers, reverse=True)
    target = int(problem.target)
    lines = [f"Sort [{a}, {b}, {c}], target {target}."]
    pairs = [((a, b), c), ((a, c), b), ((b, c), a)]
    seen: set[tuple[int, int, int]] = set()
    for (u, v), w in pairs:
        if (u, v, w) in seen:
            continue
        seen.add((u, v, w))
        need_map: dict[int, tuple[str, str]] = {}
        need_parts: list[str] = []
        if target >= w:
            r = target - w
            need_map.setdefault(r, (f"{r}+{w}={target}", "({e}) + " + str(w)))
            need_parts.append(f"{target}-{w}={r}")
        else:
            r = w - target
            need_map.setdefault(r, (f"{w}-{r}={target}", str(w) + " - ({e})"))
            need_parts.append(f"{w}-{target}={r}")
        r_add = target + w
        need_map.setdefault(r_add, (f"{r_add}-{w}={target}", "({e}) - " + str(w)))
        need_parts.append(f"{target}+{w}={r_add}")
        if w != 0 and target % w == 0:
            r_div = target // w
            need_map.setdefault(r_div, (f"{r_div}*{w}={target}", "({e}) * " + str(w)))
            need_parts.append(f"{target}/{w}={r_div}")
        if target != 0 and w % target == 0:
            r_wdiv = w // target
            need_map.setdefault(r_wdiv, (f"{w}/{r_wdiv}={target}", str(w) + " / ({e})"))
            need_parts.append(f"{w}/{target}={r_wdiv}")
        if target * w <= max(u * v, u + v):
            r_mul = target * w
            need_map.setdefault(r_mul, (f"{r_mul}/{w}={target}", "({e}) / " + str(w)))
            need_parts.append(f"{target}*{w}={r_mul}")

        cands: list[tuple[int, str]] = [
            (u + v, f"{u} + {v}"),
            (u - v, f"{u} - {v}"),
            (u * v, f"{u} * {v}"),
        ]
        if v != 0 and u % v == 0:
            cands.append((u // v, f"{u} / {v}"))

        tried: list[str] = []
        for val, expr in cands:
            tried.append(f"{expr.replace(' ', '')}={val}")
            if val in need_map:
                check_str, tmpl = need_map[val]
                final_expr = tmpl.format(e=expr)
                lines.append(
                    f"({u},{v})|{w} need [{', '.join(need_parts)}]: "
                    + ", ".join(tried)
                    + f" -> HIT {val}! {check_str}."
                )
                think = "\n".join(lines)
                return f"<think>\n{think}\n</think>\n<answer> {final_expr} </answer>"
        lines.append(
            f"({u},{v})|{w} need [{', '.join(need_parts)}]: "
            + ", ".join(tried)
            + " (no)."
        )
    return build_sft_demonstration(problem, backward_style=False)


def build_causal_forward_v2_trace(problem: CountdownProblem) -> str:
    """Build a zero-branching, 100% causal forward-first search trace for 3-operand Countdown.

    Eliminates all ``T % w == 0`` divisibility tests and 3-digit divisions by checking forward
    products ``val * w == target`` (when ``val <= target``), explicit larger-minus-smaller
    differences (zero sign-flip ambiguity), and unconditional ``T*w`` lookup for division.
    """
    if len(problem.numbers) != 3:
        return build_sft_demonstration(problem, backward_style=False)
    a, b, c = sorted(problem.numbers, reverse=True)
    target = int(problem.target)
    lines = [f"Sort [{a}, {b}, {c}], target {target}."]
    pairs = [((a, b), c), ((a, c), b), ((b, c), a)]
    seen: set[tuple[int, int, int]] = set()
    for (u, v), w in pairs:
        if (u, v, w) in seen:
            continue
        seen.add((u, v, w))
        tw = target * w
        lines.append(f"({u},{v})|{w} (T*w={tw}):")
        cands: list[tuple[int, str]] = [
            (u + v, f"{u} + {v}"),
            (u - v, f"{u} - {v}"),
            (u * v, f"{u} * {v}"),
        ]
        if v != 0 and u % v == 0:
            cands.append((u // v, f"{u} / {v}"))
        for val, expr in cands:
            compact = expr.replace(" ", "")
            # Immediate exact-lookup checks for division (avoids unnecessary arithmetic)
            if val == tw:
                lines.append(f"  {compact}={val}: /{w}={target} == T!")
                return "<think>\n" + "\n".join(lines) + f"\n</think>\n<answer> ({expr}) / {w} </answer>"
            if val > 0 and val * target == w:
                lines.append(f"  {compact}={val}: {w}/{val}={target} == T!")
                return "<think>\n" + "\n".join(lines) + f"\n</think>\n<answer> {w} / ({expr}) </answer>"
            checks: list[str] = []
            s = val + w
            checks.append(f"+{w}={s}")
            if s == target:
                lines.append(f"  {compact}={val}: " + ", ".join(checks) + " == T!")
                return "<think>\n" + "\n".join(lines) + f"\n</think>\n<answer> ({expr}) + {w} </answer>"
            if val >= w:
                d = val - w
                checks.append(f"-{w}={d}")
                if d == target:
                    lines.append(f"  {compact}={val}: " + ", ".join(checks) + " == T!")
                    return "<think>\n" + "\n".join(lines) + f"\n</think>\n<answer> ({expr}) - {w} </answer>"
            else:
                d = w - val
                checks.append(f"{w}-{val}={d}")
                if d == target:
                    lines.append(f"  {compact}={val}: " + ", ".join(checks) + " == T!")
                    return "<think>\n" + "\n".join(lines) + f"\n</think>\n<answer> {w} - ({expr}) </answer>"
            if val <= target:
                m = val * w
                checks.append(f"*{w}={m}")
                if m == target:
                    lines.append(f"  {compact}={val}: " + ", ".join(checks) + " == T!")
                    return "<think>\n" + "\n".join(lines) + f"\n</think>\n<answer> ({expr}) * {w} </answer>"
            lines.append(f"  {compact}={val}: " + ", ".join(checks))
    return build_sft_demonstration(problem, backward_style=False)


def build_causal_forward_v3_trace(problem: CountdownProblem) -> str:
    """Build a 100% causal, zero-silent-jump forward search trace for 3-operand Countdown.

    Upgrades over v2 (directly fixing all 7/256 residual errors observed in Exp10 R2-B):
      1. Evaluate exact small division ``u/v`` (when ``u % v == 0``) right after ``u-v`` and BEFORE
         ``u*v`` so small quotients (e.g. ``16/8=2``) are never skipped behind 3-digit products.
      2. Check ``+w``, larger-minus-smaller diff, and ``*w`` (when ``0 < val <= target``) FIRST,
         so ``val=1, w=T`` resolves directly via ``*w=T == T!`` without invoking division.
      3. Replace the silent ``val * target == w`` jump with an explicit ``*T={val*target}`` step
         whenever ``target < w`` and ``1 < val <= w``: if ``val * target == w``, immediately emit
         ``== w -> {w}/({compact})={target} == T!`` (pure tiny multiplication, zero division tests).
      4. Check ``val == tw`` explicitly against the printed ``T*w={tw}`` header.
    """
    if len(problem.numbers) != 3:
        return build_sft_demonstration(problem, backward_style=False)
    a, b, c = sorted(problem.numbers, reverse=True)
    target = int(problem.target)
    lines = [f"Sort [{a}, {b}, {c}], target {target}."]
    pairs = [((a, b), c), ((a, c), b), ((b, c), a)]
    seen: set[tuple[int, int, int]] = set()
    for (u, v), w in pairs:
        if (u, v, w) in seen:
            continue
        seen.add((u, v, w))
        tw = target * w
        lines.append(f"({u},{v})|{w} (T*w={tw}):")
        cands: list[tuple[int, str]] = [
            (u + v, f"{u} + {v}"),
            (u - v, f"{u} - {v}"),
        ]
        if v != 0 and u % v == 0:
            cands.append((u // v, f"{u} / {v}"))
        cands.append((u * v, f"{u} * {v}"))
        for val, expr in cands:
            compact = expr.replace(" ", "")
            if val == tw:
                lines.append(f"  {compact}={val} == T*w -> /{w}={target} == T!")
                return "<think>\n" + "\n".join(lines) + f"\n</think>\n<answer> ({expr}) / {w} </answer>"
            checks: list[str] = []
            s = val + w
            checks.append(f"+{w}={s}")
            if s == target:
                lines.append(f"  {compact}={val}: " + ", ".join(checks) + " == T!")
                return "<think>\n" + "\n".join(lines) + f"\n</think>\n<answer> ({expr}) + {w} </answer>"
            if val >= w:
                d = val - w
                checks.append(f"-{w}={d}")
                if d == target:
                    lines.append(f"  {compact}={val}: " + ", ".join(checks) + " == T!")
                    return "<think>\n" + "\n".join(lines) + f"\n</think>\n<answer> ({expr}) - {w} </answer>"
            else:
                d = w - val
                checks.append(f"{w}-{val}={d}")
                if d == target:
                    lines.append(f"  {compact}={val}: " + ", ".join(checks) + " == T!")
                    return "<think>\n" + "\n".join(lines) + f"\n</think>\n<answer> {w} - ({expr}) </answer>"
            if 0 < val <= target:
                m = val * w
                checks.append(f"*{w}={m}")
                if m == target:
                    lines.append(f"  {compact}={val}: " + ", ".join(checks) + " == T!")
                    return "<think>\n" + "\n".join(lines) + f"\n</think>\n<answer> ({expr}) * {w} </answer>"
            if target < w and 1 < val <= w:
                mt = val * target
                checks.append(f"*T={mt}")
                if mt == w:
                    lines.append(
                        f"  {compact}={val}: " + ", ".join(checks) + f" == w -> {w}/({compact})={target} == T!"
                    )
                    return "<think>\n" + "\n".join(lines) + f"\n</think>\n<answer> {w} / ({expr}) </answer>"
            lines.append(f"  {compact}={val}: " + ", ".join(checks))
    return build_sft_demonstration(problem, backward_style=False)


def build_sft_demonstration(
    problem: CountdownProblem,
    backward_style: bool = False,
    style: str = "default",
) -> str:
    """Format a concise step-by-step <think>...</think>\\n<answer>...</answer> SFT example."""
    if style == "causal_mitm":
        return build_causal_mitm_trace(problem)
    if style == "causal_forward_v2":
        return build_causal_forward_v2_trace(problem)
    if style == "causal_forward_v3":
        return build_causal_forward_v3_trace(problem)
    raw_expr = problem.solution or solve_countdown_structured(problem) or ""
    expr = minimal_parens_expr(raw_expr)
    if "(" in expr:
        flat_alt = solve_no_parens(problem.numbers, problem.target)
        if flat_alt is not None:
            expr = flat_alt
    tree = ast.parse(expr, mode="eval").body
    steps: list[str] = []
    if isinstance(tree, ast.BinOp):
        for child in (tree.left, tree.right):
            if isinstance(child, ast.BinOp):
                c_txt = ast.unparse(child)
                c_val = _fmt_frac(_eval_frac_ast(child))
                steps.append(f"{c_txt} = {c_val}")
        l_str = _fmt_frac(_eval_frac_ast(tree.left))
        r_str = _fmt_frac(_eval_frac_ast(tree.right))
        final_step = f"{l_str} {_op_symbol(tree.op)} {r_str} = {problem.target}"
        steps.append(final_step)
        if backward_style and isinstance(tree.op, (ast.Mult, ast.Div)) and len(steps) >= 2:
            # Teach target-first backward decomposition for nested mul/div expressions.
            op_sym = _op_symbol(tree.op)
            if isinstance(tree.left, ast.BinOp) and not isinstance(tree.right, ast.BinOp):
                hint = (
                    f"Work backward from {problem.target} with {r_str}: "
                    f"need {l_str} since {l_str} {op_sym} {r_str} = {problem.target}; "
                    f"form {l_str} via {steps[0]}. Check: {expr} = {problem.target}"
                )
            elif isinstance(tree.right, ast.BinOp) and not isinstance(tree.left, ast.BinOp):
                hint = (
                    f"Work backward from {problem.target} with {l_str}: "
                    f"need {r_str} since {l_str} {op_sym} {r_str} = {problem.target}; "
                    f"form {r_str} via {steps[0]}. Check: {expr} = {problem.target}"
                )
            else:
                hint = f"{'; '.join(steps)}. Check: {expr} = {problem.target}"
            return (
                f"<think>Target {problem.target} from {problem.numbers}. {hint}.</think>\n"
                f"<answer> {expr} </answer>"
            )
    thought = "; ".join(steps) if steps else f"{expr} = {problem.target}"
    return f"<think>Check {problem.numbers} to reach {problem.target}: {thought}.</think>\n<answer> {expr} </answer>"


def has_strict_single_answer_format(text: str) -> bool:
    """Require reasoning before a single trailing <answer>...</answer> tag."""
    matches = list(re.finditer(r"<answer>(.*?)</answer>", text, re.DOTALL))
    if len(matches) != 1:
        return False
    return matches[0].start() >= 16 and (len(text) - matches[0].end()) <= 20


def has_clean_stop_answer(text: str) -> bool:
    """Require one cleanly closed <answer>...</answer> without trailing babble."""
    matches = list(re.finditer(r"<answer>(.*?)</answer>", text, re.DOTALL))
    if len(matches) != 1:
        return False
    return (len(text) - matches[0].end()) <= 12


def rollout_repetition_stats(text: str) -> dict[str, float | int]:
    """Measure multi-tag spam, 5-gram text repetition, and repeated commutative candidate tries."""
    n_tags = len(re.findall(r"<answer>(.*?)</answer>", text, re.DOTALL))
    words = re.findall(r"\S+", text.lower())
    if len(words) >= 15:
        ngrams = [tuple(words[i : i + 5]) for i in range(len(words) - 4)]
        rep_5gram = 1.0 - (len(set(ngrams)) / len(ngrams))
    else:
        rep_5gram = 0.0

    # Ignore <answer>...</answer> spans when counting repeated reasoning tries so echoing
    # a sub-expression inside the final answer tag is not penalized.
    reasoning_only = re.sub(r"<answer>.*?</answer>", " ", text, flags=re.DOTALL)
    cand_matches = re.findall(r"\b\d+(?:\s*[+\-*/]\s*\d+)+\b", reasoning_only)
    seen_sigs: set[tuple[tuple[int, ...], tuple[str, ...]]] = set()
    dup_expr_count = 0
    for expr in cand_matches:
        nums = tuple(sorted(int(x) for x in re.findall(r"\d+", expr)))
        ops = tuple(sorted(re.findall(r"[+\-*/]", expr)))
        sig = (nums, ops)
        if sig in seen_sigs:
            dup_expr_count += 1
        else:
            seen_sigs.add(sig)
    return {"n_tags": n_tags, "rep_5gram": rep_5gram, "dup_expr_count": dup_expr_count}


def _apply_dedup_penalty(completion: str, raw: float) -> float:
    """Apply soft penalties for extra answer tags, 5-gram repetition, or duplicate arithmetic tries."""
    stats = rollout_repetition_stats(completion)
    n_tags = int(stats["n_tags"])
    rep_5gram = float(stats["rep_5gram"])
    dup_expr = int(stats["dup_expr_count"])
    if raw > 0.5:
        tag_pen = 0.15 * min(max(0, n_tags - 1), 3)
        rep_pen = min(0.40, max(0.0, rep_5gram - 0.15) * 1.2)
        dup_pen = min(0.25, 0.08 * dup_expr)
        return max(0.25, 1.0 - tag_pen - rep_pen - dup_pen)
    return -0.25 if (dup_expr >= 2 or rep_5gram > 0.25 or n_tags > 1) else 0.0


def _has_answer_tag_pollution(text: str) -> bool:
    """Return True if <answer>...</answer> contains '=' or non-math text pollution."""
    matches = re.findall(r"<answer>(.*?)</answer>", text, re.DOTALL)
    if not matches:
        return False
    inner = matches[-1].strip()
    return ("=" in inner) or bool(re.search(r"[a-zA-Z\\]", inner))


def evaluate_calc_expr(raw_expr: str) -> str:
    """Safely evaluate a single-step arithmetic expression via AST + Fraction (no loops/calls).

    Returns an exact integer string when integral, a reduced ``p/q`` fraction string otherwise,
    or ``"err"`` on invalid syntax, disallowed AST nodes, or division by zero.
    """
    cleaned = _normalize_expr(raw_expr)
    cleaned = re.sub(r"\\times\b|\\cdot\b", "*", cleaned)
    cleaned = re.sub(r"\\div\b", "/", cleaned)
    cleaned = re.sub(r"\\left|\\right|\$", "", cleaned).strip()
    if not cleaned or len(cleaned) > 64:
        return "err"
    try:
        node = ast.parse(cleaned, mode="eval").body
        val = _eval_frac_ast(node)
    except (SyntaxError, ZeroDivisionError, ValueError, TypeError):
        return "err"
    if val.denominator == 1:
        return str(val.numerator)
    return f"{val.numerator}/{val.denominator}"


def _normalize_reasoning_math(text: str) -> str:
    """Normalize Unicode/LaTeX arithmetic operators and <calc>/<out> tool calls for AST verification."""
    cleaned = re.sub(r"<answer>.*?</answer>", " ", text, flags=re.DOTALL)
    cleaned = re.sub(
        r"<calc>(.*?)</calc>\s*<out>(.*?)</out>",
        r" \1 = \2 ",
        cleaned,
        flags=re.DOTALL,
    )
    cleaned = re.sub(r"\\times\b|\\cdot\b|[×·]", "*", cleaned)
    cleaned = re.sub(r"\\div\b|[÷]", "/", cleaned)
    cleaned = re.sub(r"[−–—]", "-", cleaned)
    cleaned = re.sub(r"\\left|\\right|\*\*|\$", "", cleaned)
    return cleaned


def _extract_expr_int_operands_and_ops(node: ast.AST) -> tuple[list[int], list[str]] | None:
    """Collect integer literals and binary operator symbols from a simple arithmetic AST."""
    nums: list[int] = []
    ops: list[str] = []

    def _walk(cur: ast.AST) -> bool:
        if isinstance(cur, ast.Constant) and isinstance(cur.value, (int, float)) and not isinstance(cur.value, bool):
            val = cur.value
            if isinstance(val, int):
                nums.append(int(val))
                return True
            return False
        if isinstance(cur, ast.UnaryOp) and isinstance(cur.op, (ast.UAdd, ast.USub)):
            return _walk(cur.operand)
        if isinstance(cur, ast.BinOp) and isinstance(cur.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
            ops.append(_op_symbol(cur.op))
            return _walk(cur.left) and _walk(cur.right)
        return False

    if not _walk(node):
        return None
    return nums, ops


def evaluate_countdown_process_trace(
    completion: str,
    problem: CountdownProblem,
    max_states: int = 6,
    max_reward: float = 0.15,
    dup_penalty: float = 0.03,
) -> dict[str, float | int]:
    """Deterministic rule-based verifier for arithmetic faithfulness and legal state-space coverage.

    Parses intermediate ``lhs = rhs`` arithmetic equations from the reasoning trace via Python AST
    and ``Fraction`` exact evaluation (zero LLM calls). Rewards exploring distinct, legally derived
    intermediate states while strictly vetoing any arithmetic hallucination (``wrong_eqs > 0``).
    """
    text = _normalize_reasoning_math(completion)
    chain_pat = re.compile(
        r"(?<![A-Za-z0-9_])([\(\d][\d\s\(\)+\-*/]{0,42}\d\)?(?:\s*=\s*[\-\(\d](?:[\d\s\(\)+\-*/]{0,42}[\d\)])?)+)"
    )
    base_counts = Counter(int(x) for x in problem.numbers)
    derived_int_vals: set[int] = set()
    seen_states: set[tuple[tuple[int, ...], tuple[str, ...], Fraction]] = set()
    valid_eqs = 0
    wrong_eqs = 0
    dup_states = 0

    for match in chain_pat.finditer(text):
        parts = [p.strip() for p in match.group(1).split("=") if p.strip()]
        if len(parts) < 2:
            continue
        for lhs_s, rhs_s in zip(parts[:-1], parts[1:]):
            if not re.search(r"[+\-*/]", lhs_s):
                continue
            try:
                lhs_node = ast.parse(lhs_s, mode="eval").body
                rhs_node = ast.parse(rhs_s, mode="eval").body
                lhs_info = _extract_expr_int_operands_and_ops(lhs_node)
                if lhs_info is None:
                    continue
                lhs_nums, lhs_ops = lhs_info
                if not lhs_ops or len(lhs_nums) < 2 or len(lhs_nums) > len(problem.numbers):
                    continue
                val_lhs = _eval_frac_ast(lhs_node)
                val_rhs = _eval_frac_ast(rhs_node)
            except (SyntaxError, ZeroDivisionError, ValueError, TypeError):
                continue

            # Check whether lhs operands come legally from problem.numbers and/or previously derived values.
            rem = Counter(base_counts)
            legal = True
            used_base_or_derived = False
            for num in lhs_nums:
                if rem[num] > 0:
                    rem[num] -= 1
                    used_base_or_derived = True
                elif num in derived_int_vals:
                    used_base_or_derived = True
                else:
                    legal = False
                    break
            if not (legal and used_base_or_derived):
                continue

            if val_lhs != val_rhs:
                wrong_eqs += 1
                continue

            valid_eqs += 1
            if val_lhs.denominator == 1:
                derived_int_vals.add(int(val_lhs.numerator))
            sig = (tuple(sorted(lhs_nums)), tuple(sorted(lhs_ops)), val_lhs)
            if sig in seen_states:
                dup_states += 1
            else:
                seen_states.add(sig)

    n_unique = len(seen_states)
    if wrong_eqs > 0 or n_unique == 0:
        process_score = 0.0
    else:
        cov = min(n_unique, max_states) / float(max(1, max_states))
        process_score = max(0.0, float(max_reward) * cov - float(dup_penalty) * dup_states)
    return {
        "valid_eqs": valid_eqs,
        "wrong_eqs": wrong_eqs,
        "unique_states": n_unique,
        "dup_states": dup_states,
        "process_score": process_score,
    }


def count_unpaired_out_tags(completion: str) -> int:
    """Count `<out>` tags not immediately preceded by `</calc>` (model-fabricated outputs)."""
    total_outs = len(re.findall(r"<out>", completion))
    paired_outs = len(re.findall(r"</calc>\s*<out>", completion))
    return max(0, total_outs - paired_outs)


def compute_shaped_reward(
    completion: str,
    problem: CountdownProblem,
    reward_shaping: str = "none",
    completion_tokens: int | None = None,
    max_new_tokens: int = 512,
) -> tuple[float, float]:
    """Return (canonical_binary_reward, shaped_training_reward) for ablation rules."""
    raw = compute_reward(completion, problem)
    if reward_shaping == "none":
        return raw, raw
    if reward_shaping in (
        "strict_fmt",
        "strict_fmt_fail_process_faith",
        "strict_fmt_fail_process_faith_duppen",
        "strict_fmt_fail_process_faith_duppen_eff",
        "strict_fmt_fail_process_faith_duppen_nofake",
    ):
        n_dup = completion.count("(dup)</out>")
        n_fake = count_unpaired_out_tags(completion) if reward_shaping == "strict_fmt_fail_process_faith_duppen_nofake" else 0
        if raw <= 0.5 or not has_strict_single_answer_format(completion):
            pen = 0.0
            if reward_shaping in (
                "strict_fmt_fail_process_faith_duppen",
                "strict_fmt_fail_process_faith_duppen_eff",
                "strict_fmt_fail_process_faith_duppen_nofake",
            ) and n_dup > 0:
                pen += 0.03 * float(min(n_dup, 5))
            if n_fake > 0:
                pen += 0.10 * float(min(n_fake, 2))
            return raw, -pen if pen > 0.0 else 0.0
        shaped = 1.0
        if reward_shaping in (
            "strict_fmt_fail_process_faith",
            "strict_fmt_fail_process_faith_duppen",
            "strict_fmt_fail_process_faith_duppen_eff",
            "strict_fmt_fail_process_faith_duppen_nofake",
        ):
            pstats = evaluate_countdown_process_trace(completion, problem)
            wrong_eqs = int(pstats["wrong_eqs"])
            if wrong_eqs > 0:
                shaped = max(0.55, shaped - 0.08 * min(wrong_eqs, 3))
        if reward_shaping in (
            "strict_fmt_fail_process_faith_duppen",
            "strict_fmt_fail_process_faith_duppen_eff",
            "strict_fmt_fail_process_faith_duppen_nofake",
        ) and n_dup > 0:
            shaped = max(0.55, shaped - 0.05 * float(min(n_dup, 5)))
        if n_fake > 0:
            shaped = max(0.55, shaped - 0.15 * float(min(n_fake, 2)))
        if reward_shaping == "strict_fmt_fail_process_faith_duppen_eff":
            # Gently prefer concise human-style reasoning (<=4 calls -> 1.0) over 25-call brute force
            n_calc = len(re.findall(r"<calc>", completion))
            if n_calc > 4:
                shaped = max(0.55, shaped - min(0.20, 0.015 * float(n_calc - 4)))
        return raw, shaped
    if reward_shaping in (
        "strict_fmt_overlong",
        "strict_fmt_overlong_fail_process",
        "strict_fmt_overlong_fail_process_faith",
    ):
        # Zero-floor concise-success shaping: all failures strictly receive 0.0 here;
        # for *_fail_process modes, group-level logic activates process_score ONLY when
        # all G rollouts in the group fail (max(raw) <= 0.5).
        if raw <= 0.5 or not has_strict_single_answer_format(completion):
            return raw, 0.0
        shaped = 1.0
        if completion_tokens is not None and max_new_tokens > 0:
            soft_start = 0.625 * float(max_new_tokens)  # 320 tokens for max_new_tokens=512
            if completion_tokens > soft_start:
                frac = min(1.0, (float(completion_tokens) - soft_start) / max(1.0, float(max_new_tokens) - soft_start))
                shaped = 1.0 - 0.25 * frac
        if reward_shaping == "strict_fmt_overlong_fail_process_faith":
            pstats = evaluate_countdown_process_trace(completion, problem)
            wrong_eqs = int(pstats["wrong_eqs"])
            if wrong_eqs > 0:
                shaped = max(0.55, shaped - 0.08 * min(wrong_eqs, 3))
        return raw, shaped
    if reward_shaping == "stop_eos":
        shaped = raw if (raw > 0.5 and has_clean_stop_answer(completion)) else 0.0
        return raw, shaped
    if reward_shaping == "dedup_pen":
        return raw, _apply_dedup_penalty(completion, raw)
    if reward_shaping == "fmt_dedup":
        if raw > 0.5 and not has_strict_single_answer_format(completion):
            return raw, 0.0
        return raw, _apply_dedup_penalty(completion, raw)
    raise ValueError(f"Unsupported reward_shaping: {reward_shaping!r}")
