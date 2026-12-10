import ast
import inspect
from dataclasses import dataclass, field
from itertools import chain
from typing import Any, Callable, cast

from .helpers import SourceInfo, source_error_context
from .syntax import (
    BinOp,
    BoolOp,
    Domain,
    Expr,
    ExprBinOp,
    ExprBoolOp,
    ExprCall,
    ExprIfThenElse,
    ExprUnaryOp,
    Literal,
    Stmt,
    StmtAssignSingle,
    StmtCondition,
    StmtIfThenElse,
    StmtMarkov,
    StmtSample,
    UnaryOp,
    VarName,
)


@dataclass
class ParsingContext:
    # Global variables of the original function for type lookup
    global_vars: dict[str, Any]

    # Source info (filename + lines + line offset) for error reporting
    source: SourceInfo = field(default_factory=SourceInfo)

    # Parsed statements
    pal_stmts: list[Stmt] = field(default_factory=list)

    has_return: bool = field(default=False)

    non_deterministic_params: set[VarName] = field(default_factory=set)
    scalar_params: dict[VarName, Any] = field(default_factory=dict)

    # Names a loop binds to one row of a parameter per iteration (`for p in theta:`).
    # They are data, not random variables, so every pass treats them like scalar
    # parameters: opaque to constant folding, invisible to liveness.
    xs_params: set[VarName] = field(default_factory=set)

    # A loop count that is a scalar parameter must be static for JIT compilation.
    static_argnames: set[VarName] = field(default_factory=set)

    # While a function is parsed (plain_flow.py): the IR name of the variable that a
    # name read in an expression refers to.
    rename: Callable[[str], str] | None = None


def _var(name: str, ctxt: ParsingContext) -> VarName:
    """The IR variable that a name read in an expression refers to."""
    return VarName(ctxt.rename(name) if ctxt.rename is not None else name)


# Operator lookup tables for parse_expr, which runs once per AST expression node
# (millions of nodes in generated programs).
_UNARY_OP_MAP = {
    ast.Invert: UnaryOp.INVERT,
    ast.Not: UnaryOp.NOT,
    ast.USub: UnaryOp.USUB,
}
_BIN_OP_MAP = {
    ast.Add: BinOp.ADD,
    ast.Sub: BinOp.SUB,
    ast.Mult: BinOp.MUL,
    ast.Div: BinOp.DIV,
    ast.Mod: BinOp.MOD,
    ast.Pow: BinOp.POW,
}
_BOOL_OP_MAP = {ast.And: BoolOp.AND, ast.Or: BoolOp.OR}
_COMPARE_OP_MAP = {
    ast.Eq: BinOp.EQ,
    ast.NotEq: BinOp.NEQ,
    ast.Lt: BinOp.LT,
    ast.LtE: BinOp.LTE,
    ast.Gt: BinOp.GT,
    ast.GtE: BinOp.GTE,
}


def parse_dotted_name(node: ast.expr) -> str | None:
    # Resolve a chain of attribute accesses rooted at a Name into a dotted
    # string (e.g. `np.cumsum` -> "np.cumsum"). Returns None if the chain
    # bottoms out in something other than a Name (e.g. a subscript or call).
    match node:
        case ast.Name(id=name):
            return name
        case ast.Attribute(value=value, attr=attr):
            parent = parse_dotted_name(value)
            if parent is None:
                return None
            return f"{parent}.{attr}"
        case _:
            return None


def _parse_probability_table(exprs: list[ast.expr], var: str, ctxt: ParsingContext) -> Expr:
    # Desugar a probability table [a, b, c, ...] (or `var > [a, b, c, ...]`) into
    # a right-nested chain of `a if var == 0 else b if var == 1 else ...`. The chain's
    # first node records the table's length, which the compiler checks against the
    # domain of `var`.
    if len(exprs) == 0:
        raise SyntaxError("Probability table cannot be empty")
    name = VarName(var) if var == "_" else _var(var, ctxt)
    ret = parse_expr(exprs[-1], ctxt)
    for i in reversed(range(len(exprs) - 1)):
        ret = ExprIfThenElse(ExprBinOp(name, BinOp.EQ, i), parse_expr(exprs[i], ctxt), ret)
    if len(exprs) == 1:
        # One entry: its value for every value of `var`.
        ret = ExprIfThenElse(ExprBinOp(name, BinOp.EQ, 0), ret, ret)
    ret.table = (name, len(exprs))
    return ret


def parse_expr(expr: ast.expr, ctxt: ParsingContext) -> Expr:
    # Dispatch on the concrete node type by identity, most frequent types first.
    cls = type(expr)

    if cls is ast.Name:
        return _var(cast(ast.Name, expr).id, ctxt)
    if cls is ast.Constant:
        value = cast(ast.Constant, expr).value
        if not isinstance(value, Literal):
            raise SyntaxError(f"Only {Literal} literals supported")
        return value
    if cls is ast.IfExp:
        ifexp = cast(ast.IfExp, expr)
        return ExprIfThenElse(
            parse_expr(ifexp.test, ctxt),
            parse_expr(ifexp.body, ctxt),
            parse_expr(ifexp.orelse, ctxt),
        )
    if cls is ast.Compare:
        compare = cast(ast.Compare, expr)
        left = compare.left
        ops = compare.ops
        comparators = compare.comparators
        if len(ops) == 1:
            # Fast path for the overwhelmingly common single comparison.
            op0 = ops[0]
            comp0 = comparators[0]
            # Special case: `var > [a, b, c, ...]` probability-table syntax.
            if type(op0) is ast.Gt and type(left) is ast.Name and type(comp0) is ast.List:
                return _parse_probability_table(cast(ast.List, comp0).elts, cast(ast.Name, left).id, ctxt)
            return ExprBinOp(parse_expr(left, ctxt), _COMPARE_OP_MAP[op0.__class__], parse_expr(comp0, ctxt))
        operands = [parse_expr(e, ctxt) for e in [left, *comparators]]
        comparisons = [
            ExprBinOp(operands[i], _COMPARE_OP_MAP[ops[i].__class__], operands[i + 1]) for i in range(len(ops))
        ]
        return ExprBoolOp(op=BoolOp.AND, values=comparisons)
    if cls is ast.BinOp:
        binop = cast(ast.BinOp, expr)
        return ExprBinOp(
            parse_expr(binop.left, ctxt),
            _BIN_OP_MAP[binop.op.__class__],
            parse_expr(binop.right, ctxt),
        )
    if cls is ast.BoolOp:
        boolop = cast(ast.BoolOp, expr)
        return ExprBoolOp(
            op=_BOOL_OP_MAP[boolop.op.__class__],
            values=[parse_expr(v, ctxt) for v in boolop.values],
        )
    if cls is ast.UnaryOp:
        unaryop = cast(ast.UnaryOp, expr)
        return ExprUnaryOp(
            op=_UNARY_OP_MAP[unaryop.op.__class__],
            operand=parse_expr(unaryop.operand, ctxt),
        )
    if cls is ast.List:
        return _parse_probability_table(cast(ast.List, expr).elts, "_", ctxt)
    if cls is ast.Call and (name := parse_dotted_name((call := cast(ast.Call, expr)).func)) is not None:
        if name == "categorical":
            raise SyntaxError("categorical is a statement, 'x: T = categorical(w)', not part of an expression")
        args = call.args
        keywords = call.keywords
        for a in chain(args, (kw.value for kw in keywords)):
            if not isinstance(a, ast.Name):
                raise SyntaxError(
                    "Generic expressions not supported in function call arguments, please assign it to a variable first"
                )
        return ExprCall(
            func=name,
            args=[_var(cast(ast.Name, a).id, ctxt) for a in args],
            kwargs={kw.arg: _var(cast(ast.Name, kw.value).id, ctxt) for kw in keywords},
        )
    raise SyntaxError("Invalid PAL expression")


def _defined_names(stmts: list[Stmt]) -> set[VarName]:
    """Every variable bound anywhere in ``stmts``, including nested blocks."""
    names: set[VarName] = set()
    for s in stmts:
        match s:
            case StmtSample(var=var):
                names.add(var)
            case StmtAssignSingle(target_var=target):
                names.add(target)
            case StmtMarkov(vars=vs, init_block=init, statements=body):
                names |= set(vs) | _defined_names(init) | _defined_names(body)
            case StmtIfThenElse(return_vars=rvs, blocks=blocks):
                names |= set(rvs)
                for block in blocks:
                    names |= _defined_names(block)
    return names


def parse_stmt(stmt: ast.stmt, ctxt: ParsingContext) -> Stmt:
    with source_error_context(ctxt.source, getattr(stmt, "lineno", 0)):
        parsed = _parse_stmt(stmt, ctxt)
        # Stash source lineno on the parsed Stmt so the compile pass can
        # report errors against the same line.
        setattr(parsed, "lineno", getattr(stmt, "lineno", 0))
        return parsed


def _parse_stmt(stmt: ast.stmt, ctxt: ParsingContext) -> Stmt:
    match stmt:
        # Sample (annotated-assignment syntax)
        case ast.AnnAssign(
            target=ast.Name(id=var),
            annotation=ast.Name(id=support),
            value=ast.Call(
                func=ast.Name(id="sample"),
                args=[wpp_expr],
            ),
        ):
            return StmtSample(
                VarName(var),
                Domain(support),
                parse_expr(wpp_expr, ctxt),
            )
        # Flip: `x: T = flip(p)` is 1 with probability p and 0 with probability 1 - p.
        case ast.AnnAssign(
            target=ast.Name(id=var),
            annotation=ast.Name(id=support),
            value=ast.Call(func=ast.Name(id="flip"), args=[p_expr], keywords=[]),
        ):
            return StmtSample(
                VarName(var),
                Domain(support),
                ExprIfThenElse(
                    ExprBinOp(VarName("_"), BinOp.EQ, 1),
                    parse_expr(p_expr, ctxt),
                    ExprIfThenElse(
                        ExprBinOp(VarName("_"), BinOp.EQ, 0),
                        ExprBinOp(1, BinOp.SUB, parse_expr(p_expr, ctxt)),
                        0,
                    ),
                ),
            )
        # Categorical: `x: T = categorical(w)` draws `x` with weight `w[v]` for the value
        # `v`, where `w` is an array parameter or loop input of one weight per value.
        case ast.AnnAssign(
            target=ast.Name(id=var),
            annotation=ast.Name(id=support),
            value=ast.Call(func=ast.Name(id="categorical"), args=args, keywords=keywords),
        ):
            match args, keywords:
                case [ast.Name(id=w)], []:
                    pass
                case [ast.List() | ast.Tuple()], []:
                    raise SyntaxError(
                        "categorical takes an array parameter or loop input; write a literal table as sample([...])"
                    )
                case _:
                    raise SyntaxError("categorical takes one argument: an array parameter or loop input")
            weights = _var(w, ctxt)
            if weights not in ctxt.scalar_params and weights not in ctxt.xs_params:
                raise SyntaxError(
                    f"categorical takes an array parameter or loop input, and '{w}' is neither; "
                    "a weight that depends on random variables is written sample(e)"
                )
            return StmtSample(VarName(var), Domain(support), weights, categorical=True)
        # Assign (annotated-assignment syntax)
        case ast.AnnAssign(
            target=ast.Name(id=var),
            annotation=ast.Name(id=support),
            value=expr,
        ) if expr is not None:
            return StmtSample(
                VarName(var),
                Domain(support),
                ExprBinOp(VarName("_"), BinOp.EQ, parse_expr(expr, ctxt)),
                is_assign=True,
            )
        # Observe: `observe(x, v)` is `condition(x == v)`; a list of values is their
        # disjunction.
        case ast.Expr(value=ast.Call(func=ast.Name(id="observe"), args=[ast.Name(id=var), value])):
            def _eq(v: Literal | VarName) -> Expr:
                return ExprBinOp(_var(var, ctxt), BinOp.EQ, v)

            match value:
                case ast.Constant(observed_value):
                    if not (isinstance(observed_value, Literal)):
                        raise SyntaxError("Observed value must be a literal, a list of literals, or a variable")
                    return StmtCondition(_eq(observed_value))
                case ast.List(elts) if all(isinstance(e, ast.Constant) for e in elts):
                    elts = cast(list[ast.Constant], elts)
                    vals = [e.value for e in elts]
                    if not all(isinstance(v, Literal) for v in vals):
                        raise SyntaxError("Observed value must be a literal, a list of literals, or a variable")
                    vals = cast(list[Literal], vals)
                    if not vals:
                        raise SyntaxError("Observed value list must not be empty")
                    if len(vals) == 1:
                        return StmtCondition(_eq(vals[0]))
                    return StmtCondition(ExprBoolOp(BoolOp.OR, [_eq(v) for v in vals]))
                case ast.Name(id=observed_var):
                    return StmtCondition(_eq(_var(observed_var, ctxt)))
                case _:
                    raise SyntaxError("Observed value must be a literal, a list of literals, or a variable")
        # Condition
        case ast.Expr(
            value=ast.Call(
                func=ast.Name(id="condition"),
                args=[expr_node],
                keywords=condition_keywords,
            )
        ):
            for kw in condition_keywords:
                if kw.arg is None:
                    raise SyntaxError("condition() does not accept **kwargs unpacking")
                raise SyntaxError(f"Unexpected keyword argument '{kw.arg}' in condition()")

            return StmtCondition(parse_expr(expr_node, ctxt))
        case _:
            raise SyntaxError("Invalid PAL statement")


def parse_pal(tree: ast.stmt, ctxt: ParsingContext):
    tree_lineno = getattr(tree, "lineno", 1)
    with source_error_context(ctxt.source, tree_lineno):
        match tree:
            case ast.FunctionDef() as func:
                from .plain_flow import parse_plain_flow

                ctxt.pal_stmts = parse_plain_flow(func, ctxt)
            case _:
                raise SyntaxError("PAL can only be applied to function definitions")
        if not ctxt.has_return:
            raise SyntaxError("PAL functions must have a return statement")
        # Rows are bound per loop, but every later pass reads a row name as data, so a
        # random variable of the same name anywhere in the function would read the row.
        shadowed = _defined_names(ctxt.pal_stmts) & ctxt.xs_params
        if shadowed:
            raise SyntaxError(f"variable(s) {sorted(shadowed)} shadow a loop input; rename them")
        # A row exists only inside its loop's body.
        outside = ctxt.xs_params and _rows_read_outside(ctxt.pal_stmts, frozenset(ctxt.xs_params), frozenset())
        if outside:
            raise SyntaxError(
                f"loop input(s) {sorted(outside)} read outside their loop; a row exists only in the loop body"
            )


def _rows_read_outside(stmts: list[Stmt], rows: frozenset[VarName], visible: frozenset[VarName]) -> set[VarName]:
    """The rows in ``rows`` that ``stmts`` read where they are not ``visible``."""
    from .live import get_all_vars, get_use_set

    bad: set[VarName] = set()
    for s in stmts:
        match s:
            case StmtMarkov(init_block=init, repeat=repeat, statements=body, xs=xs):
                bad |= _rows_read_outside(init, rows, visible)
                if isinstance(repeat, str) and repeat in rows - visible:
                    bad.add(repeat)
                bad |= {source for _, source in xs if source in rows - visible}
                bad |= _rows_read_outside(body, rows, visible | {row for row, _ in xs})
            case StmtIfThenElse(conditions=conditions, blocks=blocks):
                for c in conditions:
                    bad |= (get_all_vars(c) & rows) - visible
                for block in blocks:
                    bad |= _rows_read_outside(block, rows, visible)
            case _ if s is not None:
                bad |= (set(get_use_set(s)) & rows) - visible
    return bad


# Names the compiled code binds in every scope it emits (compile.py): a parameter or a
# loop input of the same name would shadow it, in a loop body or a nested one.
EMITTED_NAMES = frozenset({"np", "scan", "mask", "carry", "k_onehot", "likelihood_tensor"})


def check_input_name(name: str, what: str) -> None:
    if name in EMITTED_NAMES:
        raise SyntaxError(f"The {what} '{name}' has a name the compiled code uses; rename it")


def parse_pal_parameters(f: Callable, ctxt: ParsingContext):
    for t in f.__type_params__:
        ctxt.non_deterministic_params.add(VarName(t.__name__))

    for param in inspect.signature(f).parameters.values():
        check_input_name(param.name, "parameter")
        ctxt.scalar_params[VarName(param.name)] = None if param.default is param.empty else param.default
