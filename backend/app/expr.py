"""에이전트 블록에 적는 계산식. `gripper > 50 and tries < 3` 같은 식만 계산한다.

파이썬의 eval은 서버에서 아무 코드나 실행할 수 있어 쓰지 않는다. 문법 나무를 직접 따라가며
아래에 적힌 연산만 허용하고, 나머지는 모두 거부한다.
"""

import ast
import operator
from collections.abc import Mapping

Value = float | bool
MAX_LENGTH = 200
_BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.Mod: operator.mod}
_CMP = {ast.Lt: operator.lt, ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge,
        ast.Eq: operator.eq, ast.NotEq: operator.ne}
_FUNC = {"abs": abs, "min": min, "max": max}


class ExprError(ValueError):
    pass


class Expr:
    def __init__(self, source: str) -> None:
        if len(source) > MAX_LENGTH:
            raise ExprError(f"식은 {MAX_LENGTH}자까지 쓸 수 있어요.")
        try:
            self._tree = ast.parse(source.strip(), mode="eval").body
        except (SyntaxError, ValueError, RecursionError, MemoryError) as e:
            raise ExprError(f"식을 읽지 못했어요: {source}") from e
        self.names: set[str] = set()
        self._check(self._tree)

    def _check(self, node: ast.AST) -> None:
        match node:
            case ast.Constant(value=bool() | int() | float()):
                if abs(node.value) > 1e9:
                    raise ExprError("숫자가 너무 커요.")
            case ast.Name():
                self.names.add(node.id)
            case ast.BinOp(op=op) if type(op) in _BIN:
                self._check(node.left)
                self._check(node.right)
            case ast.UnaryOp(op=ast.Not() | ast.USub()):
                self._check(node.operand)
            case ast.BoolOp():
                for v in node.values:
                    self._check(v)
            case ast.Compare(ops=ops) if all(type(o) in _CMP for o in ops):
                for v in [node.left, *node.comparators]:
                    self._check(v)
            case ast.Call(func=ast.Name(id=name), keywords=[]) if name in _FUNC and node.args:
                if name == "abs" and len(node.args) != 1 or name != "abs" and len(node.args) < 2:
                    raise ExprError(f"{name}에 넣은 값의 개수가 맞지 않아요.")
                for v in node.args:
                    self._check(v)
            case _:
                raise ExprError("숫자, 변수, 사칙연산, 비교, and, or, not, abs, min, max만 쓸 수 있어요.")

    def __call__(self, values: Mapping[str, Value]) -> Value:
        try:
            result = self._eval(self._tree, values)
        except ZeroDivisionError as e:
            raise ExprError("0으로 나눌 수 없어요.") from e
        if not isinstance(result, bool) and not abs(result) < 1e12:  # 무한대와 NaN도 여기서 걸린다
            raise ExprError("계산 결과가 너무 커요.")
        return result

    def _eval(self, node: ast.AST, values: Mapping[str, Value]) -> Value:
        match node:
            case ast.Constant():
                return node.value
            case ast.Name():
                if node.id not in values:
                    raise ExprError(f"변수 {node.id}에 아직 값이 없어요.")
                return values[node.id]
            case ast.BinOp():
                return _BIN[type(node.op)](self._eval(node.left, values), self._eval(node.right, values))
            case ast.UnaryOp(op=ast.Not()):
                return not self._eval(node.operand, values)
            case ast.UnaryOp():
                return -self._eval(node.operand, values)
            case ast.BoolOp(op=ast.And()):
                return all(self._eval(v, values) for v in node.values)
            case ast.BoolOp():
                return any(self._eval(v, values) for v in node.values)
            case ast.Compare():
                left = self._eval(node.left, values)
                for op, right_node in zip(node.ops, node.comparators, strict=True):
                    right = self._eval(right_node, values)
                    if not _CMP[type(op)](left, right):
                        return False
                    left = right
                return True
            case ast.Call():
                return _FUNC[node.func.id](*[self._eval(a, values) for a in node.args])
        raise ExprError("계산할 수 없는 식이에요.")
