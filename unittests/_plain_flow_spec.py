"""An independent model of ``if``/``for`` programs, for differential testing.

* :func:`check` decides whether a program is valid, from the rules of the language
  (README, "The language"), without using PAL's front end.
* :func:`run` computes the unnormalized joint distribution of a valid program's returned
  variables by enumerating its executions with Python's semantics.
* :class:`Generator` writes random programs, valid and invalid.

A program here uses the domains ``Bool`` and ``Fin3`` and the parameters ``p`` (a
probability), ``obs`` and ``obs2`` (arrays of numbers), ``grid`` (an array of rows, which an
inner loop can run over) and ``n`` (a loop count)."""

from __future__ import annotations

import ast
import random
from dataclasses import dataclass

import numpy as np

DOMAINS = {"Bool": [False, True], "Fin3": [0, 1, 2]}
PARAMS = {"p": 0.3, "obs": np.array([1, 0, 1]), "obs2": np.array([0, 1, 1]),
          "grid": np.array([[1, 0], [0, 1], [1, 1]]), "n": 2}
ARGS = ("p", "obs", "obs2", "grid", "n")
HEADER = """from pal import Bool, Fin, condition, observe, sample  # noqa: F401

Fin3 = Fin(3)
"""


class Reject(Exception):
    pass


# ---------------------------------------------------------------------------
# Validity
# ---------------------------------------------------------------------------

@dataclass
class _Var:
    type: str
    has_value: bool


_INPUT = "input"  # a loop input in scope: a number
_ROW = "row"  # a loop input in scope that is itself an array: only a loop can read it


def check(func: ast.FunctionDef) -> str | None:
    """``None`` if ``func`` is valid, else why not."""
    try:
        _Checker().function(func)
    except Reject as e:
        return str(e)
    return None


class _Checker:
    def __init__(self):
        self.returned = False
        self.params = set(PARAMS)

    def function(self, func: ast.FunctionDef) -> None:
        self.block(func.body, [{}], top=True, in_loop=False)
        if not self.returned:
            raise Reject("no return")

    def lookup(self, x, scopes):
        for scope in reversed(scopes):
            if x in scope:
                return scope[x]
        return None

    def reads(self, expr: ast.AST, scopes, self_name: str | None = None) -> None:
        calls = {id(n.func) for n in ast.walk(expr) if isinstance(n, ast.Call)}
        for node in ast.walk(expr):
            if not isinstance(node, ast.Name) or id(node) in calls or node.id in ("_",) or node.id in self.params:
                continue
            if node.id == self_name:
                continue
            v = self.lookup(node.id, scopes)
            if v == _INPUT:
                continue
            if v == _ROW:
                raise Reject(f"read of the row {node.id}")
            if not isinstance(v, _Var) or not v.has_value:
                raise Reject(f"read of {node.id}")

    def block(self, stmts, scopes, top: bool, in_loop: bool) -> None:
        assigned: set[str] = set()
        for s in stmts:
            if self.returned:
                raise Reject("statement after return")
            match s:
                case ast.Pass():
                    pass
                case ast.AnnAssign(target=ast.Name(id=x), annotation=ast.Name(id=t), value=None):
                    if x in self.params or self.lookup(x, scopes) is not None:
                        raise Reject(f"declaration of visible {x}")
                    scopes[-1][x] = _Var(t, False)
                case ast.AnnAssign(target=ast.Name(id=x), annotation=ast.Name(id=t), value=v) if v is not None:
                    self.assign(x, t, v, scopes, assigned)
                case ast.Assign(targets=[ast.Name(id=x)], value=v):
                    self.assign(x, None, v, scopes, assigned)
                case ast.Expr(value=ast.Call(func=ast.Name(id="observe" | "condition"), args=args)):
                    for a in args:
                        self.reads(a, scopes)
                case ast.Return(value=v):
                    if not top:
                        raise Reject("return inside a block")
                    for e in v.elts if isinstance(v, ast.Tuple) else [v]:
                        var = self.lookup(e.id, scopes) if isinstance(e, ast.Name) else None
                        if not isinstance(var, _Var) or not var.has_value:
                            raise Reject("return of a non-variable")
                    self.returned = True
                case ast.If(test=test, body=body, orelse=orelse):
                    self.reads(test, scopes)
                    self.if_(body, orelse, scopes, in_loop)
                case ast.For():
                    self.for_(s, scopes)
                case _:
                    raise Reject(f"statement {type(s).__name__}")

    def assign(self, x, t, v, scopes, assigned) -> None:
        if x in assigned:
            raise Reject(f"{x} assigned twice in a block")
        assigned.add(x)
        if x in self.params:
            raise Reject(f"assignment to parameter {x}")
        old = self.lookup(x, scopes)
        if old in (_INPUT, _ROW):
            raise Reject(f"assignment to loop input {x}")
        source = self.lookup(v.id, scopes) if isinstance(v, ast.Name) else None
        if t is None and isinstance(source, _Var):
            # x = y: x names y's value.
            if not source.has_value:
                raise Reject(f"read of {v.id}")
            t = source.type
            if old is not None and old.type != t:
                raise Reject(f"type of {x}")
        else:
            if t is None:
                if old is None:
                    raise Reject(f"untyped {x}")
                t = old.type
            elif old is not None and old.type != t:
                raise Reject(f"type of {x}")
            self.reads(v, scopes, self_name=x if old is None or not old.has_value else None)
            self.tables(v, t, scopes)
        scopes[-1][x] = _Var(t, True)

    def tables(self, expr: ast.AST, t: str, scopes) -> None:
        """Each table has one entry per value of the variable it is indexed by: ``_`` (of
        type ``t``) for ``[...]``, and ``x`` for ``x > [...]``."""
        match expr:
            case ast.List(elts=elts):
                if len(elts) != len(DOMAINS[t]):
                    raise Reject(f"table of {len(elts)} entries over {t}")
                for e in elts:
                    self.tables(e, t, scopes)
            case ast.Compare(left=ast.Name(id=x), ops=[ast.Gt()], comparators=[ast.List(elts=elts)]):
                var = self.lookup(x, scopes)
                if isinstance(var, _Var) and len(elts) != len(DOMAINS[var.type]):
                    raise Reject(f"table of {len(elts)} entries over {x}")
                for e in elts:
                    self.tables(e, t, scopes)
            case _:
                for child in ast.iter_child_nodes(expr):
                    self.tables(child, t, scopes)

    def if_(self, body, orelse, scopes, in_loop) -> None:
        envs = []
        for b in (body, orelse):
            scopes.append({})
            self.block(b, scopes, top=False, in_loop=in_loop)
            envs.append(scopes.pop())
        names = {x for env in envs for x in env}
        for x in names:
            before = self.lookup(x, scopes)
            if isinstance(before, _Var):
                if not before.has_value and not all(x in env for env in envs):
                    raise Reject(f"{x} assigned in one branch only")
                scopes[-1][x] = _Var(before.type, True)
            elif all(x in env for env in envs):
                types = {env[x].type for env in envs}
                if len(types) == 1:  # else a different local in each branch
                    scopes[-1][x] = _Var(types.pop(), all(env[x].has_value for env in envs))

    def for_(self, s: ast.For, scopes) -> None:
        if s.orelse:
            raise Reject("for-else")
        rows: list[str] = []
        sources: list[str] = []
        match s.target, s.iter:
            case ast.Name(id=i), ast.Call(func=ast.Name(id="range"), args=[count]):
                if i != "_" and any(isinstance(m, ast.Name) and m.id == i for b in s.body for m in ast.walk(b)):
                    raise Reject("range index read")
                match count:
                    case ast.Constant(value=int(k)) if k >= 0:
                        pass
                    case ast.Name(id=c) if c in self.params:
                        pass
                    case ast.Name(id=c):
                        var = self.lookup(c, scopes)
                        if not isinstance(var, _Var) or not var.has_value:
                            raise Reject(f"loop count {c}")
                    case _:
                        raise Reject("loop count")
            case ast.Name(id=r), ast.Name(id=a):
                rows, sources = [r], [a]
            case ast.Tuple(elts=ts), ast.Call(func=ast.Name(id="zip"), args=args):
                rows, sources = [t.id for t in ts], [a.id for a in args]
            case _:
                raise Reject("loop form")
        if len(set(rows)) != len(rows):
            raise Reject("repeated loop input")
        kinds = []
        for r, a in zip(rows, sources):
            if r in self.params or self.lookup(r, scopes) is not None:
                raise Reject("loop input")
            if a in ("obs", "obs2") or self.lookup(a, scopes) == _ROW:
                kinds.append(_INPUT)
            elif a == "grid":
                kinds.append(_ROW)
            else:
                raise Reject("loop source")
        scopes.append(dict(zip(rows, kinds)))
        self.block(s.body, scopes, top=False, in_loop=True)
        env = scopes.pop()
        for x, var in env.items():
            if var in (_INPUT, _ROW):
                continue
            before = self.lookup(x, scopes)
            if isinstance(before, _Var):
                if not before.has_value:
                    raise Reject(f"{x} has no value before its loop")
                scopes[-1][x] = _Var(before.type, True)


# ---------------------------------------------------------------------------
# Semantics
# ---------------------------------------------------------------------------

@dataclass
class _World:
    env: dict
    types: dict
    weight: float


def run(func: ast.FunctionDef) -> np.ndarray:
    """The unnormalized joint distribution of a valid program's returned variables."""
    worlds = [_World({}, {}, 1.0)]
    for s in func.body:
        if isinstance(s, ast.Return):
            names = [e.id for e in (s.value.elts if isinstance(s.value, ast.Tuple) else [s.value])]
            return _joint(worlds, names)
        worlds = _exec(s, worlds)
    raise AssertionError("no return")


def _joint(worlds, names) -> np.ndarray:
    shape = None
    out = None
    for w in worlds:
        doms = [DOMAINS[w.types[x]] for x in names]
        if out is None:
            shape = tuple(len(d) for d in doms)
            out = np.zeros(shape)
        out[tuple(d.index(w.env[x]) for d, x in zip(doms, names))] += w.weight
    if out is None:
        raise _Empty(names)
    return out


class _Empty(Exception):
    """No execution survives; the shape is unknown here."""


def _eval(expr: ast.expr, env: dict):
    return eval(compile(ast.Expression(expr), "<spec>", "eval"), {}, {**PARAMS, **env})


def _weight(node: ast.expr, env: dict):
    """A weight. A table ``[w0, w1, ...]`` has one entry per value of ``_``, and
    ``x > [...]`` one per value of ``x``."""
    match node:
        case ast.List(elts=elts):
            return _weight(elts[_index(env["_"])], env)
        case ast.Compare(left=ast.Name(id=x), ops=[ast.Gt()], comparators=[ast.List(elts=elts)]):
            return _weight(elts[_index(env[x])], env)
        case _:
            return _eval(node, env)


def _index(v) -> int:
    return int(v)


def _domain_value(t: str, value):
    for d in DOMAINS[t]:
        if d == value:
            return d
    return None


def _set(w: _World, x: str, t: str, value, weight: float) -> _World:
    return _World({**w.env, x: value}, {**w.types, x: t}, w.weight * weight)


def _exec_block(stmts, worlds):
    for s in stmts:
        worlds = _exec(s, worlds)
    return worlds


def _bound_types(stmts) -> dict[str, str]:
    """The names, with their types, that a block's annotated statements bind and that
    stay visible at its end, including those that every branch of a nested ``if`` binds
    with one type. (A name that a block first binds by ``x = y`` is not in it; the
    generated programs have none.)"""
    types: dict[str, str] = {}
    for s in stmts:
        match s:
            case ast.AnnAssign(target=ast.Name(id=x), annotation=ast.Name(id=t)):
                types[x] = t
            case ast.If(body=body, orelse=orelse):
                a, b = _bound_types(body), _bound_types(orelse)
                types.update({x: t for x, t in a.items() if b.get(x) == t})
    return types


def _keep(worlds: list[_World], names: set[str]) -> list[_World]:
    """``worlds`` without the names outside ``names`` (a block's locals at its end), with
    the worlds this makes identical merged, their weights added: otherwise each loop
    iteration multiplies the worlds, and nested loops make them exponential."""
    merged: dict[tuple, _World] = {}
    for w in worlds:
        env = {k: v for k, v in w.env.items() if k in names}
        types = {k: v for k, v in w.types.items() if k in names}
        key = (tuple(sorted((k, _frozen(v)) for k, v in env.items())), tuple(sorted(types.items())))
        if key in merged:
            merged[key].weight += w.weight
        else:
            merged[key] = _World(env, types, w.weight)
    return list(merged.values())


def _frozen(v):
    """A loop input's row (an array) as a key; numbers as they are."""
    return tuple(np.asarray(v).ravel().tolist()) if np.ndim(v) else v


def _visible(worlds: list[_World]) -> set[str]:
    return set(worlds[0].types) | set(worlds[0].env) if worlds else set()


def _exec(s: ast.stmt, worlds: list[_World]) -> list[_World]:
    match s:
        case ast.Pass():
            return worlds
        case ast.AnnAssign(target=ast.Name(id=x), annotation=ast.Name(id=t), value=None):
            return [_World(w.env, {**w.types, x: t}, w.weight) for w in worlds]
        case ast.AnnAssign(target=ast.Name(id=x), annotation=ast.Name(id=t), value=v):
            return [nw for w in worlds for nw in _assign(w, x, t, v)]
        case ast.Assign(targets=[ast.Name(id=x)], value=ast.Name(id=y)) if all(
            y in w.env and y in w.types for w in worlds
        ):
            return [_set(w, x, w.types[y], w.env[y], 1.0) for w in worlds]
        case ast.Assign(targets=[ast.Name(id=x)], value=v):
            return [nw for w in worlds for nw in _assign(w, x, w.types[x], v)]
        case ast.Expr(value=ast.Call(func=ast.Name(id="condition"), args=[e])):
            return [w for w in worlds if _eval(e, w.env)]
        case ast.Expr(value=ast.Call(func=ast.Name(id="observe"), args=[ast.Name(id=x), c])):
            return [w for w in worlds if w.env[x] == _eval(c, w.env)]
        case ast.If(test=test, body=body, orelse=orelse):
            then_types, else_types = _bound_types(body), _bound_types(orelse)
            keep = _visible(worlds) | {x for x, t in then_types.items() if else_types.get(x) == t}
            yes = [w for w in worlds if _eval(test, w.env)]
            no = [w for w in worlds if not _eval(test, w.env)]
            return _keep(_exec_block(body, yes) + _exec_block(orelse, no), keep)
        case ast.For(target=target, iter=it, body=body):
            keep = _visible(worlds)
            match it:
                case ast.Call(func=ast.Name(id="range"), args=[count]):
                    out = []
                    for w in worlds:
                        k = int(_eval(count, w.env))
                        ws = [w]
                        for _ in range(k):
                            ws = _keep(_exec_block(body, ws), keep)
                        out += ws
                    return out
                case _:
                    names = [t.id for t in target.elts] if isinstance(target, ast.Tuple) else [target.id]
                    if not worlds:
                        return worlds
                    # A source is a parameter or an enclosing loop's row, the same in every world.
                    sources = [a.id for a in it.args] if isinstance(it, ast.Call) else [it.id]
                    arrays = [PARAMS[a] if a in PARAMS else worlds[0].env[a] for a in sources]
                    for row in zip(*arrays):
                        values = [int(v) if np.ndim(v) == 0 else np.asarray(v) for v in row]
                        worlds = [_World({**w.env, **dict(zip(names, values))}, w.types, w.weight)
                                  for w in worlds]
                        worlds = _keep(_exec_block(body, worlds), keep)
                    return worlds
    raise AssertionError(f"unexpected statement {ast.dump(s)}")


def _assign(w: _World, x: str, t: str, v: ast.expr) -> list[_World]:
    """``x: t = v``: a sample, or a deterministic assignment, which weighs each value
    of ``t`` by whether it equals ``v``. Either way the weights over ``t`` are normalized."""
    sample = isinstance(v, ast.Call) and isinstance(v.func, ast.Name) and v.func.id == "sample"
    weights = []
    for d in DOMAINS[t]:
        env = {**w.env, "_": d}
        if x not in w.env:
            env[x] = d  # no earlier value: x on the right is the new value
        weights.append(float(_weight(v.args[0], env)) if sample else float(d == _eval(v, env)))
    total = sum(weights)
    if total == 0:
        return []
    return [_set(w, x, t, d, wt / total) for d, wt in zip(DOMAINS[t], weights) if wt > 0]


# ---------------------------------------------------------------------------
# Programs
# ---------------------------------------------------------------------------

NAMES = ["a", "b", "c", "x", "y", "z"]
INPUTS = ["r", "s", "q"]


class Generator:
    """Random programs over ``Bool`` and ``Fin3``. With ``mistakes`` at 0 most programs
    follow the rules; at each choice, with probability ``mistakes``, the generator
    breaks one on purpose (an out-of-scope read, a second assignment in a block, a
    wrong type, an assignment in only one branch, a loop input hiding another, ...)."""

    def __init__(self, seed: int, mistakes: float = 0.08):
        self.rng = random.Random(seed)
        self.mistakes = mistakes
        self.rows: list[str] = []  # the enclosing loops' inputs that are rows of grid

    def chance(self, p: float) -> bool:
        return self.rng.random() < p

    def mistake(self) -> bool:
        return self.chance(self.mistakes)

    # ----- programs -----

    def program(self, name: str) -> str:
        self.known: dict[str, str] = {}  # every name generated so far, with a type
        scope = _Scope({}, {})
        body = self.block(scope, depth=0, in_loop=False, inputs=[], size=self.rng.randint(2, 6))
        pool = list(scope.values)
        if not pool or self.mistake():
            pool = list(self.known) or NAMES
        ret = self.rng.sample(pool, min(len(pool), self.rng.choice([1, 1, 2])))
        lines = [f"def {name}({', '.join(ARGS)}):"] + ["    " + ln for ln in body]
        lines.append(f"    return {', '.join(ret)}")
        return "\n".join(lines) + "\n"

    def block(self, scope: "_Scope", depth: int, in_loop: bool, inputs: list[str], size: int) -> list[str]:
        """A block's lines; ``scope`` becomes what is visible at its end."""
        lines: list[str] = []
        assigned: set[str] = set()
        for _ in range(size):
            lines += self.stmt(scope, assigned, depth, in_loop, inputs)
        return lines

    # ----- reads -----

    def read(self, scope, t: str | None = None) -> str | None:
        pool = [x for x, xt in scope.values.items() if t is None or xt == t]
        if self.mistake():
            pool = [x for x, xt in self.known.items() if t is None or xt == t] or pool
        return self.rng.choice(pool) if pool else None

    def bool_expr(self, scope, inputs, test: bool = False) -> str:
        """A Boolean expression; with ``test`` (an if's test or a condition), also one
        whose truth is tested, such as a Fin3 variable."""
        options = ["True"]
        v, w, u = self.read(scope, "Bool"), self.read(scope, "Bool"), self.read(scope, "Fin3")
        w = w or v
        if v:
            options += [v, f"not {v}", f"{v} and {w}", f"{v} or {w}"]
        if u:
            options += [f"{u} == {self.rng.randint(0, 2)}", f"{u} < 2"]
        if inputs:
            options.append(f"{self.rng.choice(inputs)} == 1")
        if test and u:
            options += [u, f"{u} and {self.read(scope) or u}", f"not {u} or {self.read(scope) or u}"]
        return self.rng.choice(options)

    def fin_expr(self, scope) -> str:
        options = [str(self.rng.randint(0, 2))]
        u, v = self.read(scope, "Fin3"), self.read(scope, "Bool")
        if u:
            options += [u, f"{u} + 1 if {u} < 2 else 0", f"2 - {u}"]
        if v:
            options.append(f"2 if {v} else 0")
        return self.rng.choice(options)

    def row(self, t) -> str:
        if t == "Bool" and self.chance(0.3):
            return "[1 - p, p]"
        return "[" + ", ".join(str(self.rng.choice([0.1, 0.2, 0.5, 0.7, 1.0, 0])) for _ in DOMAINS[t]) + "]"

    def weight(self, target: str, t: str, scope, has_value: bool) -> str:
        roll = self.rng.random()
        v = self.read(scope)
        if roll < 0.4 or v is None:
            return self.row(t)
        vt = scope.values.get(v) or self.known.get(v, "Bool")
        if roll < 0.75:
            return f"{v} > [{', '.join(self.row(t) for _ in DOMAINS[vt])}]"
        if roll < 0.87:
            return f"0.8 if _ == {v} else 0.2"
        # The target in its own weight: its earlier value if it has one, else itself.
        other = v if has_value else self.rng.choice(DOMAINS[t])
        return f"0.9 if {target} == {other} else 0.1"

    # ----- statements -----

    def target(self, scope, assigned: set[str], in_loop: bool) -> tuple[str, str | None]:
        """A name to assign, and its type if it has one already."""
        if self.mistake():
            x = self.rng.choice(NAMES)
            return x, scope.values.get(x) or scope.declared.get(x)
        outer = [x for x in [*scope.values, *([] if in_loop else scope.declared)] if x not in assigned]
        fresh = [x for x in NAMES if x not in scope.values and x not in scope.declared and x not in assigned]
        if outer and (not fresh or self.chance(0.4)):
            x = self.rng.choice(outer)
            return x, scope.values.get(x) or scope.declared.get(x)
        return (self.rng.choice(fresh), None) if fresh else (self.rng.choice(NAMES), None)

    def assign_line(self, x: str, t: str | None, scope, inputs) -> str:
        has_value = x in scope.values
        if t is None:
            t = self.rng.choice(["Bool", "Fin3"])
            annotate = True
        else:
            annotate = self.chance(0.3)
            if self.mistake():
                t = "Fin3" if t == "Bool" else "Bool"
        roll = self.rng.random()
        same = [y for y, yt in scope.values.items() if yt == t and y != x]
        if roll < 0.45:
            rhs = f"sample({self.weight(x, t, scope, has_value)})"
        elif roll < 0.6 and same and not annotate:
            rhs = self.rng.choice(same)
        else:
            rhs = self.bool_expr(scope, inputs) if t == "Bool" else self.fin_expr(scope)
        scope.values[x] = t
        scope.declared.pop(x, None)
        self.known[x] = t
        return f"{x}: {t} = {rhs}" if annotate else f"{x} = {rhs}"

    def stmt(self, scope, assigned, depth, in_loop, inputs) -> list[str]:
        kinds = ["assign"] * 4 + ["declare", "condition", "observe"]
        if depth < 2:
            kinds += ["if", "if", "for", "for"]
            if self.rows:  # in a loop over grid: an inner loop over the row is the point
                kinds += ["for"] * 4
        kind = self.rng.choice(kinds)
        if kind == "assign":
            x, t = self.target(scope, assigned, in_loop)
            assigned.add(x)
            return [self.assign_line(x, t, scope, inputs)]
        if kind == "declare":
            fresh = [x for x in NAMES if x not in scope.values and x not in scope.declared]
            x = self.rng.choice(fresh if fresh and not self.mistake() else NAMES)
            t = self.rng.choice(["Bool", "Fin3"])
            scope.declared[x] = t
            self.known[x] = t
            return [f"{x}: {t}"]
        if kind == "condition":
            return [f"condition({self.bool_expr(scope, inputs, test=True)})"]
        if kind == "observe":
            x = self.read(scope)
            if x is None:
                return []
            c = self.rng.choice(inputs) if inputs and self.chance(0.6) else str(self.rng.randint(0, 1))
            return [f"observe({x}, {c})"]
        if kind == "if":
            return self.if_(scope, depth, in_loop, inputs)
        return self.for_(scope, depth, inputs)

    def if_(self, scope, depth, in_loop, inputs) -> list[str]:
        test = self.bool_expr(scope, inputs, test=True)
        then_scope, else_scope = scope.copy(), scope.copy()
        then = self.block(then_scope, depth + 1, in_loop, inputs, self.rng.randint(1, 3))
        has_else = self.chance(0.75)
        other = self.block(else_scope, depth + 1, in_loop, inputs, self.rng.randint(1, 3)) if has_else else []
        # A declared name that one branch assigns, the other assigns too.
        for x, t in scope.declared.items():
            if (x in then_scope.values) != (x in else_scope.values) and not self.mistake():
                if x in then_scope.values:
                    other.append(self.assign_line(x, t, else_scope, inputs))
                    has_else = True
                else:
                    then.append(self.assign_line(x, t, then_scope, inputs))
        lines = [f"if {test}:"] + ["    " + ln for ln in then or ["pass"]]
        if has_else:
            lines += ["else:"] + ["    " + ln for ln in other or ["pass"]]
        for x in then_scope.values.keys() & else_scope.values.keys():
            if then_scope.values[x] == else_scope.values[x] and (x in scope.values or x in scope.declared
                                                                 or x not in scope.values):
                scope.values[x] = then_scope.values[x]
                scope.declared.pop(x, None)
        return lines

    def for_(self, scope, depth, inputs) -> list[str]:
        roll = self.rng.random()
        rows: list[str] = []
        if roll < 0.45:
            counts = ["0", "1", "2", "n"] + list(scope.values)
            header = f"for _ in range({self.rng.choice(counts)}):"
        elif roll < 0.85:
            unused = [r for r in INPUTS if r not in inputs and r not in self.rows]
            r = self.rng.choice(unused or INPUTS) if not self.mistake() else self.rng.choice(NAMES + INPUTS)
            rows = [r]
            # Inside a loop over grid, an inner loop mostly runs over the row.
            if self.rows and self.chance(0.6):
                source = self.rng.choice(self.rows)
            elif self.chance(0.5):
                source = "grid"
            else:
                source = self.rng.choice(["obs", "obs2", *self.rows])
            header = f"for {r} in {source}:"
        else:
            rows = ["r", "s"]
            header = "for r, s in zip(obs, obs2):"
        body_scope = scope.copy()
        # A row of grid is itself an array: an inner loop can run over it, but nothing reads it.
        vector = rows if rows and header.endswith(" in grid:") else []
        self.rows += vector
        try:
            numbers = [r for r in rows if r not in vector]
            body = self.block(body_scope, depth + 1, True, inputs + numbers, self.rng.randint(1, 3))
        finally:
            del self.rows[len(self.rows) - len(vector):]
        return [header] + ["    " + ln for ln in body or ["pass"]]


@dataclass
class _Scope:
    values: dict[str, str]  # visible names with a value, and their types
    declared: dict[str, str]  # visible names declared without a value

    def copy(self) -> "_Scope":
        return _Scope(dict(self.values), dict(self.declared))
