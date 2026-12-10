"""Parsing a PAL function, with its ``if`` and ``for``, into the IR.

A program writes branching and loops as ordinary Python::

    final: Bool                          # declared; the if assigns it
    if cheating:
        loaded: Bool = False
        for r in rolls:                  # loop state: `loaded`, reassigned in the body
            now: Bool = sample(loaded > [[1 - switch, switch], [back, 1 - back]])
            ...
            loaded = now
        final = loaded
    else:
        ...
        final = False

:func:`parse_plain_flow` turns such a function body into IR statements: ``StmtIfThenElse`` and
``StmtMarkov``, whose results and loop state it works out from the assignments.
Simple statements go through :func:`parse.parse_stmt`, with the expressions' variable
names mapped to their IR names (``ParsingContext.rename``).

A block assigns each name at most once. The exception is what ``if`` and ``for`` need
to say what flows out of them: a branch or a loop
body may assign (once) a name that has a value, or is declared, before the ``if`` or
the loop. A read sees the latest assignment; on the right of an assignment to ``x``,
``x`` is the value before it, if there is one. ``x = y`` for a random variable ``y``
binds no new variable: ``x`` names ``y``'s value from then on.

The IR binds each name once in its scope, so a name assigned in a branch or loop body
and before it gets two IR names. The later binding in a block keeps the name and the
earlier one gets ``x_0`` (or ``x_1``, ...: a name the function does not use); a loop's
state thus keeps the name, and its initial value is ``x_0``.

* ``if E: B1 else: B2`` (a missing ``else`` included; an ``elif`` chain is one ``if``
  with a branch per test): its results are
  the names visible before the ``if`` that a branch assigns, and the names that every
  branch binds. A branch that leaves a result alone keeps its value from before the
  ``if``. A name declared with a bare annotation (``x: T``) has no value until an
  ``if`` assigns it in every branch. An ``if`` without results only reweights the
  outcomes (by conditioning in a branch, say).
* ``for _ in range(n)``, ``for r in a``, ``for r, s in zip(a, b)``: the loop state is
  the names visible before the loop that the body assigns. ``n`` is an integer
  literal, a parameter, or a random variable; ``a`` and ``b`` are parameters, or the
  inputs of an enclosing loop, whose leading axis is the iteration, and the loop runs
  once per row: loops nest, and an inner loop can run over a row of a multi-dimensional
  parameter. An initial value that only the loop reads is computed in the loop's init
  block.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Iterable

from .helpers import source_error_context
from .live import get_use_set
from .parse import check_input_name, parse_expr, parse_stmt
from .syntax import (
    Stmt,
    StmtAssignSingle,
    StmtIfThenElse,
    StmtMarkov,
    StmtReturn,
    StmtSample,
    StmtYield,
    VarName,
)

if TYPE_CHECKING:
    from .parse import ParsingContext


def parse_plain_flow(func: ast.FunctionDef, ctxt: ParsingContext) -> list[Stmt]:
    """The IR statements of ``func``."""
    parser = _PlainFlow(func, ctxt)
    ctxt.rename = parser.ir_of
    try:
        return parser.block(func.body, top=True)
    finally:
        ctxt.rename = None


@dataclass(frozen=True)
class _Binding:
    ir: str | None  # the IR variable holding the value; None while only declared
    type: ast.expr | None  # the annotation, when known


_ROW = _Binding(ir=None, type=None)  # a per-iteration input: data, not a variable

# Names an expression may read besides variables, parameters and loop inputs: the
# variable being sampled, and NaN.
_NAMES = frozenset({"_", "NaN"})

def _is_variable(b: _Binding | None) -> bool:
    return b is not None and b is not _ROW


def _assigned(stmts: Iterable[ast.stmt], order: list[str] | None = None) -> list[str]:
    """The names that ``stmts`` assign, at any depth of ``if`` and ``for``, in order of
    first assignment."""
    order = [] if order is None else order
    for s in stmts:
        match s:
            case ast.Assign(targets=[ast.Name(id=x)]) | ast.AnnAssign(target=ast.Name(id=x), value=ast.expr()):
                if x not in order:
                    order.append(x)
            case ast.If(body=b, orelse=o):
                _assigned(b, order)
                _assigned(o, order)
            case ast.For(body=b):
                _assigned(b, order)
    return order


def _check_domain(t: ast.expr) -> None:
    if not isinstance(t, ast.Name):
        raise SyntaxError(
            f"The type '{ast.unparse(t)}' must be the name of a domain, such as Bool or a name "
            "bound to Fin(n)"
        )


def _loops(stmts: list[ast.stmt]) -> Iterable[ast.For]:
    """The ``for`` statements in ``stmts``, at any depth of ``if`` and ``for``. Only
    statements are visited: a program's expressions (its weight tables) can be large."""
    for s in stmts:
        match s:
            case ast.For(body=b):
                yield s
                yield from _loops(b)
            case ast.If(body=b, orelse=o):
                yield from _loops(b)
                yield from _loops(o)


def _called(call: ast.Call) -> str | None:
    return call.func.id if isinstance(call.func, ast.Name) else None


def _at(stmt: Stmt, node: ast.AST) -> Stmt:
    setattr(stmt, "lineno", getattr(node, "lineno", 0))
    return stmt


class _PlainFlow:
    def __init__(self, func: ast.FunctionDef, ctxt: ParsingContext):
        self.func = func
        self.ctxt = ctxt
        self.params = set(ctxt.scalar_params)
        self.taken: set[str] | None = None  # every name in the function, once needed
        self.scopes: list[dict[str, _Binding]] = [{}]
        self.ir_scopes: list[set[str]] = [set()]
        # The loop inputs of every loop, and the names local to a branch or loop body
        # that has ended (with the line of its `if` or `for`), for error messages.
        self.inputs = {
            t.id
            for f in _loops(func.body)
            if not (isinstance(f.iter, ast.Call) and _called(f.iter) == "range")
            for t in (f.target.elts if isinstance(f.target, ast.Tuple) else [f.target])
            if isinstance(t, ast.Name)
        }
        self.ended: dict[str, tuple[str, int]] = {}

    # ----- names -----

    def ir_of(self, x: str) -> str:
        """The IR name that a read of ``x`` refers to (``ParsingContext.rename``)."""
        b = self.lookup(x)
        if b is None and x not in self.params and x not in _NAMES:
            if x in self.inputs:
                raise SyntaxError(f"'{x}' is a loop input; it is defined only inside its loop")
            if x in self.ended:
                kind, line = self.ended[x]
                where = "before the 'if' or in every branch" if kind == "if" else "before the loop"
                raise SyntaxError(
                    f"'{x}' is assigned only inside the '{kind}' at line {line}; to read it here, assign it {where}"
                )
            raise SyntaxError(f"'{x}' is not defined")
        if not _is_variable(b):
            return x
        if b.ir is None:
            raise SyntaxError(f"'{x}' is read before it is assigned")
        return b.ir

    def lookup(self, x: str) -> _Binding | None:
        for scope in reversed(self.scopes):
            if x in scope:
                return scope[x]
        return None

    def fresh(self, x: str) -> str:
        if self.taken is None:
            self.taken = {n.id for n in ast.walk(self.func) if isinstance(n, ast.Name)} | self.params
            self.taken |= {a.arg for a in self.func.args.args}
        k = 0
        while f"{x}_{k}" in self.taken:
            k += 1
        self.taken.add(f"{x}_{k}")
        return f"{x}_{k}"

    def ir_name(self, x: str, later: Callable[[str], bool]) -> str:
        """The IR name for a new binding of ``x``: ``x`` itself unless the IR scope
        already holds it, an enclosing scope sees ``x``, the block assigns ``x`` again
        later (``later(x)``), or a loop of the function has an input named ``x`` (the
        IR reads a loop input's name as data throughout the function)."""
        if (
            x in self.inputs
            or any(x in s for s in self.scopes[:-1])
            or later(x)
            or any(x in s for s in self.ir_scopes)
        ):
            return self.fresh(x)
        return x

    def bind(self, x: str, b: _Binding) -> None:
        self.scopes[-1][x] = b
        if b.ir is not None:
            self.ir_scopes[-1].add(b.ir)

    def assignable(self, x: str) -> _Binding | None:
        if x in self.params:
            raise SyntaxError(f"'{x}' is a parameter of the model function; it cannot be assigned")
        b = self.lookup(x)
        if b is _ROW:
            raise SyntaxError(f"'{x}' is a per-iteration input of a loop; it cannot be assigned")
        return b

    def distinct(self, names: list[str], at: ast.AST, out: list[Stmt]) -> list[VarName]:
        """``names`` with repeats replaced by copies, for a ``yield`` or ``return``."""
        result: list[VarName] = []
        for n in names:
            if n in result:
                c = self.fresh(n)
                out.append(_at(StmtAssignSingle(VarName(c), VarName(n)), at))
                n = c
            result.append(VarName(n))
        return result

    # ----- blocks -----

    def block(self, stmts: list[ast.stmt], top: bool = False) -> list[Stmt]:
        """Parse one block in the innermost scope."""
        last: dict[str, int] = {}  # the index of the last statement that assigns each name
        for i, s in enumerate(stmts):
            for x in _assigned([s]):
                last[x] = i
        out: list[Stmt] = []
        assigned: set[str] = set()  # the names this block's own statements assign
        for i, s in enumerate(stmts):
            with source_error_context(self.ctxt.source, getattr(s, "lineno", 0)):
                match s:
                    case ast.Assign(targets=[ast.Name(id=x)]) | ast.AnnAssign(target=ast.Name(id=x), value=ast.expr()):
                        if x in assigned:
                            raise SyntaxError(
                                f"'{x}' is already assigned in this block: a block assigns each name once"
                            )
                        assigned.add(x)
                self.stmt(s, lambda x, i=i: last.get(x, -1) > i, out, top)
        return out

    def nested(self, stmts: list[ast.stmt], at: ast.stmt) -> tuple[list[Stmt], dict[str, _Binding]]:
        """Parse a branch in a new scope; return it and the scope."""
        self.scopes.append({})
        self.ir_scopes.append(set())
        try:
            return self.block(stmts), self.scopes[-1]
        finally:
            self.end_scope("if", at)

    def end_scope(self, kind: str, at: ast.stmt) -> None:
        for x, b in self.scopes.pop().items():
            if b is not _ROW:
                self.ended[x] = (kind, self.ctxt.source.file_lineno(getattr(at, "lineno", 0)))
        self.ir_scopes.pop()

    def parsed(self, s: ast.stmt) -> Stmt:
        return parse_stmt(s, self.ctxt)

    def assign(self, s: ast.stmt, x: str, t: ast.expr, value: ast.expr, later, out: list[Stmt]) -> None:
        """``x: t = value``, a sample or a deterministic assignment, as a new binding of ``x``."""
        _check_domain(t)
        old = self.assignable(x)
        if old is not None and old.type is not None and ast.dump(old.type) != ast.dump(t):
            raise SyntaxError(f"'{x}' was declared as {ast.unparse(old.type)}, not {ast.unparse(t)}")
        ir = self.ir_name(x, later)
        if old is None or old.ir is None:
            # No earlier value: `x` in its own weight is the variable being sampled.
            self.bind(x, _Binding(ir=ir, type=t))
        node = s if isinstance(s, ast.AnnAssign) else ast.copy_location(
            ast.AnnAssign(target=ast.Name(id=x, ctx=ast.Store()), annotation=t, value=value, simple=1), s
        )
        parsed = self.parsed(node)
        assert isinstance(parsed, StmtSample)
        parsed.var = VarName(ir)
        out.append(parsed)
        self.bind(x, _Binding(ir=ir, type=t))

    def stmt(self, s: ast.stmt, later: Callable[[str], bool], out: list[Stmt], top: bool) -> None:
        if self.ctxt.has_return:
            raise SyntaxError("No statements allowed after return statement")
        match s:
            case ast.Pass():
                pass
            case ast.AnnAssign(target=ast.Name(id=x), annotation=t, value=None):
                _check_domain(t)
                if self.assignable(x) is not None:
                    raise SyntaxError(f"'{x}' is already declared")
                self.bind(x, _Binding(ir=None, type=t))
            case ast.AnnAssign(target=ast.Name(id=x), annotation=t, value=v) if v is not None:
                self.assign(s, x, t, v, later, out)
            case ast.Assign(targets=[ast.Name(id=x)], value=v):
                old = self.assignable(x)
                source = self.lookup(v.id) if isinstance(v, ast.Name) else None
                if _is_variable(source):
                    # `x = y`: x names y's value; no new variable.
                    if source.ir is None:
                        raise SyntaxError(f"'{v.id}' is read before it is assigned")
                    if old is not None and old.type is not None and source.type is not None and (
                        ast.dump(old.type) != ast.dump(source.type)
                    ):
                        raise SyntaxError(
                            f"'{x}' is {ast.unparse(old.type)}, but '{v.id}' is {ast.unparse(source.type)}"
                        )
                    t = old.type if old is not None and old.type is not None else source.type
                    self.bind(x, _Binding(ir=source.ir, type=t))
                elif old is None or old.type is None:
                    raise SyntaxError(f"'{x}' needs a type: write '{x}: T = ...' or declare '{x}: T' first")
                else:
                    self.assign(s, x, old.type, v, later, out)
            case ast.Expr(value=ast.Yield() | ast.YieldFrom()):
                raise SyntaxError("'yield' is not a PAL statement: a branch or a loop gives its result by assigning it")
            case ast.With():
                raise SyntaxError("'with' is not a PAL statement: write branches with 'if' and loops with 'for'")
            case ast.Return(value=v):
                if not top:
                    raise SyntaxError("'return' must be the last statement of the function")
                elts = v.elts if isinstance(v, ast.Tuple) else [v] if v is not None else []
                if not all(isinstance(e, ast.Name) for e in elts):
                    raise SyntaxError("Return values must be variables")
                names = self.distinct([self.ir_of(e.id) for e in elts], s, out)
                self.ctxt.has_return = True
                out.append(_at(StmtReturn(names), s))
            case ast.If():
                self.if_(s, later, out)
            case ast.For():
                self.for_(s, later, out)
            case ast.While():
                raise SyntaxError("PAL loops are bounded: use 'for _ in range(n):' or 'for r in a:'")
            case ast.Break() | ast.Continue():
                raise SyntaxError("'break' and 'continue' are not supported: PAL loops run a fixed number of times")
            case _:
                # Anything else is a simple statement, or not PAL (the parser reports it).
                out.append(self.parsed(s))

    # ----- if -----

    def if_(self, s: ast.If, later, out: list[Stmt]) -> None:
        # An if/elif/else chain is one if with a branch per test, and the else.
        tests, bodies, node = [s.test], [s.body], s
        while len(node.orelse) == 1 and isinstance(node.orelse[0], ast.If):
            node = node.orelse[0]
            tests.append(node.test)
            bodies.append(node.body)
        bodies.append(node.orelse)
        conditions = []
        for t in tests:
            with source_error_context(self.ctxt.source, getattr(t, "lineno", 0)):
                conditions.append(parse_expr(t, self.ctxt))
        branches = [self.nested(body, s) for body in bodies]

        # Results: names visible before the if that a branch assigns, then names that
        # every branch binds, in order of first assignment.
        order: list[str] = []
        for _, env in branches:
            order += [x for x in env if x not in order]
        # A new name that every branch binds with one type is visible after the if;
        # without a value if some branch only declares it. With different types, it
        # is a different local in each branch.
        new_names = [
            x for x in order
            if self.lookup(x) is None
            and all(x in env for _, env in branches)
            and len({ast.dump(env[x].type) for _, env in branches}) == 1
        ]
        declared = [x for x in new_names if any(env[x].ir is None for _, env in branches)]
        results = [x for x in order if self.lookup(x) is not None or (x in new_names and x not in declared)]

        targets: list[VarName] = []
        new: dict[str, _Binding] = {}
        for x in results:
            # One type: every assignment to a name visible before the if is checked
            # against its type, and a new name is a result only with one type.
            before = self.lookup(x)
            t = before.type if before is not None else branches[0][1][x].type
            ir = self.ir_name(x, later)
            targets.append(VarName(ir))
            new[x] = _Binding(ir=ir, type=t)

        blocks: list[list[Stmt]] = []
        yields: list[list[VarName]] = []
        for stmts, env in branches:
            values = []
            for x in results:
                b = env[x] if x in env else self.lookup(x)
                if b is None or b.ir is None:
                    raise SyntaxError(f"'{x}' is assigned in only one branch of the 'if'")
                values.append(b.ir)
            names = self.distinct(values, s, stmts)
            stmts.append(_at(StmtYield(names), s))
            blocks.append(stmts)
            yields.append(names)

        out.append(_at(StmtIfThenElse(return_vars=targets, conditions=conditions, blocks=blocks, yields=yields), s))
        for x, b in new.items():
            self.bind(x, b)
        for x in declared:
            self.bind(x, _Binding(ir=None, type=branches[0][1][x].type))

    # ----- for -----

    def for_(self, s: ast.For, later, out: list[Stmt]) -> None:
        if s.orelse:
            raise SyntaxError("A PAL 'for' loop has no 'else' block")
        repeat: int | VarName | None = None
        rows: list[str] = []
        sources: list[str] = []
        match s.target, s.iter:
            case ast.Name(id=i), ast.Call(func=ast.Name(id="range"), args=[n], keywords=[]):
                if i != "_" and any(isinstance(m, ast.Name) and m.id == i for b in s.body for m in ast.walk(b)):
                    raise SyntaxError("A 'range' loop has no index variable: write 'for _ in range(n):'")
                match n:
                    case ast.Constant(value=int(k)) if k >= 0:
                        repeat = k
                    case ast.Name(id=name):
                        if self.lookup(name) is _ROW:
                            raise SyntaxError(
                                f"The count in 'range(n)' cannot be the loop input '{name}': a loop's count "
                                "is fixed when the program is compiled"
                            )
                        repeat = VarName(self.ir_of(name))
                        if name in self.params:
                            self.ctxt.static_argnames.add(VarName(name))
                    case _:
                        raise SyntaxError(
                            "The count in 'range(n)' must be a non-negative integer literal, a parameter, "
                            "or a variable"
                        )
            case ast.Name(id=r), ast.Name(id=a):
                rows, sources = [r], [a]
            case ast.Tuple(elts=targets), ast.Call(func=ast.Name(id="zip"), args=args, keywords=[]) if (
                all(isinstance(t, ast.Name) for t in targets)
                and all(isinstance(a, ast.Name) for a in args)
                and len(targets) == len(args)
            ):
                rows = [t.id for t in targets]
                sources = [a.id for a in args]
            case _:
                raise SyntaxError(
                    "A PAL 'for' loop has the form 'for _ in range(n):', 'for r in a:' or "
                    "'for r, s in zip(a, b):', where a and b are parameters or an enclosing loop's inputs"
                )
        if len(set(rows)) != len(rows):
            raise SyntaxError("The loop inputs must have distinct names")
        for r, a in zip(rows, sources):
            check_input_name(r, "loop input")
            if a not in self.params and self.lookup(a) is not _ROW:
                raise SyntaxError(
                    f"'{a}' must be a parameter of the model function, or an enclosing loop's input, to loop over it"
                )
            if self.lookup(r) is not None or r in self.params:
                raise SyntaxError(f"The loop input '{r}' would hide a variable or parameter of the same name")
        self.ctxt.xs_params.update(VarName(r) for r in rows)

        # The loop state: names visible before the loop that the body assigns.
        carries = [x for x in _assigned(s.body) if _is_variable(self.lookup(x))]
        inits: list[str] = []
        for x in carries:
            b = self.lookup(x)
            assert b is not None
            if b.ir is None:
                raise SyntaxError(f"'{x}' has no value before the loop that assigns it")
            inits.append(b.ir)
        states = [self.ir_name(x, later) for x in carries]

        self.scopes.append({})
        self.ir_scopes.append(set())
        try:
            for x, st in zip(carries, states):
                self.bind(x, _Binding(ir=st, type=self.lookup(x).type))
            for r in rows:
                self.scopes[-1][r] = _ROW
            body = self.block(s.body)
            ends = [self.scopes[-1][x].ir for x in carries]
        finally:
            self.end_scope("for", s)
        body.append(_at(StmtYield(self.distinct(ends, s, body)), s))

        # An initial value that only the loop reads moves into the loop's init block,
        # whose yield the state takes over without a copy: `init (x_0 <- e; ret x_0)`.
        init_block = self.take_initial_values(carries, inits, repeat, out)
        init_block.append(_at(StmtYield(self.distinct(inits, s, init_block)), s))

        loop = StmtMarkov(
            vars=[VarName(st) for st in states],
            init_block=init_block,
            repeat=repeat,
            statements=body,
            xs=[(VarName(r), VarName(a)) for r, a in zip(rows, sources)],
        )
        out.append(_at(loop, s))
        for x, st in zip(carries, states):
            self.bind(x, _Binding(ir=st, type=self.lookup(x).type))

    def take_initial_values(
        self, carries: list[str], inits: list[str], repeat: int | VarName | None, out: list[Stmt]
    ) -> list[Stmt]:
        """Remove from ``out``, and return in order, the statements that bind a loop's
        initial values and that nothing else reads: no later statement of the block,
        no other name (an alias), no other carry, and not the loop's count."""
        taken: list[int] = []
        for x, i in zip(carries, inits):
            k = next(
                (k for k in range(len(out) - 1, -1, -1) if isinstance(out[k], StmtSample) and out[k].var == i),
                None,
            )
            if k is None or inits.count(i) > 1 or i == repeat:
                continue
            if any(i in get_use_set(st) for st in out[k + 1 :]):
                continue
            if any(b.ir == i and y != x for scope in self.scopes for y, b in scope.items() if _is_variable(b)):
                continue
            taken.append(k)
        moved = [out[k] for k in sorted(taken)]
        for k in sorted(taken, reverse=True):
            del out[k]
        return moved
