"""LaTeX as tokens, written one way. The same picture can be written in many ways (x^{2}, x ^ 2, { x } ^ { 2 }, extra
spaces); the reader learns and is scored on one of them: no spacing commands, no braces that change nothing, a single
token without braces after ^ _ and \\sqrt, the lower script before the upper one."""
from __future__ import annotations

import re

TOKEN = re.compile(r"\\[a-zA-Z]+|\\.|[^\s]")
SPACING = {"\\,", "\\;", "\\:", "\\!", "\\ ", "\\quad", "\\qquad", "~", "\\hfill", "\\hfil", "\\null", "\\nonumber", "\\displaystyle",
           "\\textstyle", "\\scriptstyle", "\\scriptscriptstyle", "\\limits", "\\nolimits", "\\protect", "\\notag"}
SAME = {"\\ne": "\\neq", "\\leq": "\\le", "\\geq": "\\ge", "\\rightarrow": "\\to", "\\gets": "\\leftarrow", "\\lbrace": "\\{",
        "\\rbrace": "\\}", "\\vert": "|", "\\Vert": "\\|", "\\dots": "\\ldots", "\\dotsc": "\\ldots", "\\dotsb": "\\cdots", "\\bf": "\\mathbf",
        "\\rm": "\\mathrm", "\\cal": "\\mathcal", "\\it": "\\mathit", "\\dfrac": "\\frac", "\\tfrac": "\\frac", "\\land": "\\wedge", "\\lor": "\\vee",
        "\\prime": "'", "\\operatorname": "\\mathrm", "\\mbox": "\\mathrm", "\\text": "\\mathrm", "\\textrm": "\\mathrm", "\\hbox": "\\mathrm", "\\ast": "*",
        "\\lbrack": "[", "\\rbrack": "]", "\\colon": ":", "\\boldmath": "\\mathbf"}
OLD_FONT = {"\\bf", "\\rm", "\\cal", "\\it"}                            # { \bf x } : from here to the end of the group
FONT = {"\\mathbf", "\\mathrm", "\\mathcal", "\\mathit", "\\mathbb", "\\mathfrak", "\\mathsf", "\\mathtt", "\\boldsymbol", "\\bm"}
ONE = FONT | {"\\sqrt", "\\hat", "\\bar", "\\tilde", "\\vec", "\\dot", "\\ddot", "\\widehat", "\\widetilde", "\\overline", "\\underline", "\\overrightarrow",
              "\\acute", "\\grave", "\\check", "\\breve", "\\overbrace", "\\underbrace", "\\pmod"}
TWO = {"\\frac", "\\binom", "\\stackrel", "\\overset", "\\underset"}


def tokens(s: str) -> list[str]:
    return TOKEN.findall(s.replace("\\ ", " "))


def join(toks: list[str]) -> str:
    """Tokens as LaTeX that TeX and mathtext can read: a space only where a command would run into a letter or digit."""
    out = ""
    for t in toks:
        if out and t[0].isalnum() and re.search(r"\\[a-zA-Z]+$", out):
            out += " "
        out += t
    return out


def _parse(t: list[str], i: int, stop: str | None) -> tuple[list, int]:
    """-> a list of items: a str, ("group", items), ("cmd", name, [args]), ("sub"|"sup", items)"""
    out: list = []
    while i < len(t):
        x = t[i]
        if x == stop:
            return out, i + 1
        if x in SPACING:
            i += 1
            continue
        if x == "{":
            g, i = _parse(t, i + 1, "}")
            out.append(("group", g))
        elif x == "}":
            i += 1
        elif x in "^_" or SAME.get(x, x) in TWO or SAME.get(x, x) in ONE:
            if x in OLD_FONT:
                g, i = _parse(t, i + 1, stop)
                out.append(("cmd", SAME[x], [g]))
                return out, i
            name, i, args = SAME.get(x, x), i + 1, []
            if x == "\\sqrt" and i < len(t) and t[i] == "[":
                g, i = _parse(t, i + 1, "]")
                args.append(("opt", g))
            for _ in range(2 if name in TWO else 1):
                while i < len(t) and t[i] in SPACING:
                    i += 1
                if i >= len(t):
                    args.append([])
                elif t[i] == "{":
                    g, i = _parse(t, i + 1, "}")
                    args.append(g)
                elif SAME.get(t[i], t[i]) in ONE or SAME.get(t[i], t[i]) in TWO:
                    sub, i = _parse_one(t, i)
                    args.append(sub)
                else:
                    args.append([SAME.get(t[i], t[i])])
                    i += 1
            out.append(("sup" if x == "^" else "sub", args[0]) if x in "^_" else ("cmd", name, args))
        else:
            out.append(SAME.get(x, x))
            i += 1
    return out, i


def _parse_one(t, i):
    """One command with its arguments, as an argument without braces (x^\\frac12 is rare but happens)."""
    n = 2 if SAME.get(t[i], t[i]) in TWO else 1
    j, depth, seen = i + 1, 0, 0
    while j < len(t) and seen < n:
        depth += (t[j] == "{") - (t[j] == "}")
        seen += depth == 0
        j += 1
    got, _ = _parse(t[i:j], 0, None)
    return got, j


def _write(items: list, top: bool = False) -> list[str]:
    out: list[str] = []
    k = 0
    while k < len(items):
        x = items[k]
        if isinstance(x, str):
            out.append(x)
        elif x[0] == "group":
            out += _write(x[1])                                  # braces around a group change nothing in the picture
        elif x[0] in ("sub", "sup"):
            pair = {}
            while k < len(items) and not isinstance(items[k], str) and items[k][0] in ("sub", "sup") and items[k][0] not in pair:
                pair[items[k][0]] = items[k][1]
                k += 1
            for name, sign in (("sub", "_"), ("sup", "^")):
                if name in pair:
                    body = _write(pair[name])
                    if name == "sup" and body and set(body) == {"'"}:
                        out += body
                    elif body:
                        out += [sign] + (body if len(body) == 1 else ["{", *body, "}"])
            continue
        else:
            _, name, args = x
            out.append(name)
            for a in args:
                if isinstance(a, tuple) and a[0] == "opt":
                    out += ["[", *_write(a[1]), "]"]
                else:
                    out += ["{", *_write(a), "}"]
        k += 1
    return out


def canonical(s: str | list[str]) -> list[str]:
    t = tokens(s) if isinstance(s, str) else list(s)
    got, _ = _parse(t, 0, None)
    return _write(got, True)


def balanced(toks: list[str]) -> bool:
    d = 0
    for t in toks:
        d += (t == "{") - (t == "}")
        if d < 0:
            return False
    return d == 0 and sum(t == "\\left" for t in toks) == sum(t == "\\right" for t in toks)
