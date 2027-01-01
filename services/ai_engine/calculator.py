"""Safe AST-based mathematical expression evaluator (never guesses arithmetic)."""
import ast
import math
import operator
import re
from typing import Optional

_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}

_FUNCS = {
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,
    "log10": math.log10,
    "abs": abs,
    "round": round,
    "factorial": math.factorial,
}

_CONSTS = {"pi": math.pi, "e": math.e}


def _eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.Name) and node.id in _CONSTS:
        return _CONSTS[node.id]
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return float(_OPS[type(node.op)](_eval_node(node.left), _eval_node(node.right)))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return float(_OPS[type(node.op)](_eval_node(node.operand)))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS:
        args = [_eval_node(a) for a in node.args]
        return float(_FUNCS[node.func.id](*args))
    raise ValueError("Unsupported mathematical expression")


def try_evaluate_math(query: str) -> Optional[str]:
    """Extract and safely evaluate a math expression if the query is a direct calculation."""
    cleaned = query.lower().strip()
    cleaned = re.sub(r"^(what is|calculate|compute|solve|evaluate)\s+", "", cleaned).strip(" ?.")
    cleaned = cleaned.replace("^", "**").replace("×", "*").replace("÷", "/")
    if not re.search(r"[\d\+\-\*\/\(\)]", cleaned):
        return None
    if not re.fullmatch(r"[0-9a-zA-Z\.\+\-\*\/\(\)\,\s]+", cleaned):
        return None
    if not any(op in cleaned for op in ("+", "-", "*", "/", "sqrt", "sin", "cos", "log", "factorial")):
        return None
    try:
        tree = ast.parse(cleaned, mode="eval")
        val = _eval_node(tree)
        if abs(val - round(val)) < 1e-9:
            return str(int(round(val)))
        return f"{val:.6g}"
    except Exception:
        return None
