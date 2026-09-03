"""
Static check for the %-format bug class that broke this pipeline twice.

Prose about percentages and %-formatting do not mix, and the failure is not obvious by
eye: in `"trained on 80% and ..." % value`, the sequence `% a` is a *valid* conversion
specifier (space flag, `%a` float-hex), so Python does not complain about a stray percent
sign -- it silently expects an extra argument and raises "not enough arguments for format
string" at runtime, in a script that otherwise imports and parses cleanly. A naive
"look for a bare %" regex misses it for exactly the same reason.

This walks the AST of every script in the folder, finds each `str % (...)` expression with
a literal left operand and a statically-countable right operand, and compares the number
of conversions the string demands against the number of arguments supplied. Run it before
a long pipeline rather than discovering the mismatch after forty minutes of compute.

    python check_format_strings.py
"""
import ast
import glob
import io
import os
import re
import sys

# The full CPython conversion grammar, including the flag characters that make a literal
# percent followed by a space read as a conversion.
CONV = re.compile(r"""
    %                                   # start
    (?:\((?P<key>[^)]*)\))?             # optional mapping key
    (?P<flags>[-#0\ +]*)                # flags -- the space flag is the trap
    (?P<width>\*|\d+)?                  # width
    (?:\.(?P<prec>\*|\d+))?             # precision
    [hlL]?                              # length modifier, ignored
    (?P<conv>[diouxXeEfFgGcrsa%])       # conversion
""", re.VERBOSE)


def count_conversions(s):
    """Return (n_positional_args_required, uses_mapping)."""
    n, mapping = 0, False
    for m in CONV.finditer(s):
        if m.group("conv") == "%":
            continue                    # %% is an escaped literal, consumes nothing
        if m.group("key") is not None:
            mapping = True
            continue
        n += 1
        for part in ("width", "prec"):
            if m.group(part) == "*":
                n += 1                  # a * takes its value from the argument list
    return n, mapping


def supplied_count(node):
    """How many arguments the right operand provides, or None if not statically known."""
    if isinstance(node, ast.Tuple):
        if any(isinstance(e, ast.Starred) for e in node.elts):
            return None
        return len(node.elts)
    if isinstance(node, ast.Dict) or isinstance(node, ast.DictComp):
        return "mapping"
    # A single non-tuple operand supplies exactly one value -- unless it is a call or name
    # that might itself be a tuple at runtime, which cannot be settled statically.
    if isinstance(node, (ast.Constant, ast.JoinedStr, ast.BinOp, ast.Compare,
                         ast.ListComp, ast.List)):
        return 1
    if isinstance(node, (ast.Call, ast.Name, ast.Attribute, ast.Subscript,
                         ast.IfExp, ast.GeneratorExp)):
        return 1                        # the overwhelmingly common case in this codebase
    return None


def check(path):
    src = io.open(path, encoding="utf-8").read()
    try:
        tree = ast.parse(src)
    except SyntaxError as exc:
        return [(getattr(exc, "lineno", 0), "SYNTAX ERROR: %s" % exc.msg)]

    problems = []
    for node in ast.walk(tree):
        if not (isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mod)):
            continue
        left = node.left
        if not (isinstance(left, ast.Constant) and isinstance(left.value, str)):
            continue
        need, mapping = count_conversions(left.value)
        got = supplied_count(node.right)
        if mapping or got in (None, "mapping"):
            continue
        if need != got:
            snippet = left.value.replace("\n", "\\n")[:90]
            problems.append((node.lineno,
                             "format string wants %d argument(s), %d supplied: %r"
                             % (need, got, snippet)))
    return problems


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    files = sorted(glob.glob(os.path.join(here, "*.py")))
    total = 0
    for path in files:
        if os.path.basename(path) == os.path.basename(__file__):
            continue
        problems = check(path)
        rel = os.path.relpath(path, here)
        if problems:
            total += len(problems)
            for lineno, msg in problems:
                print("%s:%d  %s" % (rel, lineno, msg))
        else:
            print("%-32s OK" % rel)
    print("\n%d problem(s)" % total)
    return 1 if total else 0


if __name__ == "__main__":
    raise SystemExit(main())
