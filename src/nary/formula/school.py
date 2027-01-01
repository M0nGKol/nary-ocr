"""Random formulas of the kind found in Khmer school books and exam papers (grades 7 to 12): fractions, roots, powers, equations,
limits, derivatives, integrals, sums, vectors, sets, trigonometry, physics and chemistry. im2latex is theoretical physics,
so numbers, units and simple school maths are rare there."""
from __future__ import annotations

import random

GREEK = ["\\alpha", "\\beta", "\\gamma", "\\theta", "\\lambda", "\\mu", "\\pi", "\\rho", "\\sigma", "\\varphi", "\\omega", "\\Delta", "\\Omega", "\\epsilon"]
GREEK = [g + " " for g in GREEK]
V = list("xyzabcnmkuvt") + ["x"] * 8 + ["y"] * 3
REL = ["=", "=", "=", "=", "<", ">", "\\le ", "\\ge ", "\\neq ", "\\approx "]
FUN = ["\\sin", "\\cos", "\\tan", "\\ln", "\\log", "\\cot"]


def num(r, big=False):
    k = r.random()
    if k < 0.72:
        return str(r.randint(0, 999 if big else 30))
    if k < 0.9:
        return f"{r.randint(0, 99)}{r.choice('.,')}{r.randint(0, 99)}"
    return f"{r.randint(1, 999)}{r.choice(',')}{r.randint(0, 999):03d}"


def atom(r):
    k = r.random()
    return num(r) if k < 0.35 else r.choice(V) if k < 0.85 else r.choice(GREEK) if k < 0.95 else f"{r.choice(V)}_{{{r.choice('0123456789nkij')}}}"


def term(r, d=0):
    k = r.random()
    if d > 2 or k < 0.35:
        return atom(r)
    e = lambda: expr(r, d + 1)
    if k < 0.5:
        return f"{r.choice(['', num(r)])}{r.choice(V)}^{{{r.choice(['2', '2', '3', 'n', num(r), '-1', 'n+1'])}}}"
    if k < 0.66:
        return f"\\frac{{{e()}}}{{{e()}}}"
    if k < 0.76:
        return f"\\sqrt{{{e()}}}" if r.random() < 0.8 else f"\\sqrt[{r.choice('3345n')}]{{{e()}}}"
    if k < 0.84:
        return f"\\left({e()}\\right)" + r.choice(["", "", "^{2}", "^{3}", "^{n}"])
    if k < 0.92:
        return f"{r.choice(FUN)}{r.choice(['', '^{2}'])}{r.choice([' ' + r.choice(V + GREEK), '(' + atom(r) + ')'])}"
    if k < 0.96:
        return f"{r.choice(['e', 'e', '2', '10'])}^{{{r.choice(['-', ''])}{atom(r)}}}"
    return f"|{e()}|"


def expr(r, d=0):
    out = ("-" if r.random() < 0.1 else "") + term(r, d)
    for _ in range(r.choice([0, 0, 1, 1, 2, 3] if d == 0 else [0, 0, 0, 1, 1, 2])):
        out += r.choice(["+", "-", "+", "-", "\\times ", "\\cdot ", "", "\\div ", "\\pm "]) + term(r, d)
    return out


def _lim(r): return f"\\lim_{{{r.choice('xn')}\\to {r.choice(['0', '1', '2', '\\infty ', '+\\infty ', '-\\infty ', '0^{+}', 'a'])}}}{r.choice(['', '\\left(', ''])}".replace("\\left(", "") + term(r) + r.choice(["", "=" + num(r)])
def _int(r): return f"{r.choice(['I=', 'S=', '', ''])}\\int{r.choice(['', f'_{{{num(r)}}}^{{{num(r)}}}', '_{0}^{\\pi }', '_{a}^{b}'])}{expr(r, 1)}d{r.choice('xtu')}" + r.choice(["", "+C", "=" + num(r)])
def _sum(r): return f"{r.choice(['S_{n}=', ''])}\\sum_{{{r.choice('kin')}={r.choice('01')}}}^{{{r.choice(['n', '\\infty ', num(r)])}}}{term(r, 1)}"
def _der(r): return r.choice(["f'(x)", "y'", "\\frac{dy}{dx}", "f''(x)", "g'(x)", "\\frac{d^{2}y}{dx^{2}}"]) + "=" + expr(r)
def _fun(r): return r.choice(["f(x)", "y", "g(x)", "P(x)", "u_{n}", "u_{n+1}", "S_{n}", "A", "B", "D"]) + "=" + expr(r)
def _eq(r): return expr(r) + r.choice(REL) + expr(r, 1)
def _quad(r): return f"{r.choice(['', num(r)])}x^{{2}}{r.choice('+-')}{num(r)}x{r.choice('+-')}{num(r)}{r.choice(['=0', '=0', '>0', '<0', ''])}"
def _delta(r): return r.choice(["\\Delta =b^{2}-4ac", "x_{1,2}=\\frac{-b\\pm \\sqrt{\\Delta }}{2a}", "x=\\frac{-b\\pm \\sqrt{b^{2}-4ac}}{2a}", f"\\Delta ={num(r)}^{{2}}-4({num(r)})({num(r)})={num(r, True)}"])
def _vec(r):
    a, b = r.sample(["AB", "AC", "BC", "MN", "u", "v", "n", "i", "j", "k", "OA"], 2)
    return r.choice([f"\\vec{{{a}}}=({num(r)},{num(r)},{num(r)})", f"\\overrightarrow{{{a}}}+\\overrightarrow{{{b}}}", f"\\vec{{{a}}}\\cdot \\vec{{{b}}}={num(r)}", f"|\\vec{{{a}}}|=\\sqrt{{{expr(r, 1)}}}"])
def _set(r): return r.choice([f"{r.choice(V)}\\in \\mathbb{{{r.choice('RNZQ')}}}", f"A\\cap B=\\{{{num(r)},{num(r)}\\}}", f"D=\\mathbb{{R}}-\\{{{num(r)}\\}}", f"P(A\\cup B)=P(A)+P(B)-P(A\\cap B)", f"x\\in \\left[{num(r)},{num(r)}\\right]", "A\\subset B", f"P(A)=\\frac{{{num(r)}}}{{{num(r)}}}"])
def _prob(r): return r.choice([f"C({num(r)},{num(r)})=\\frac{{{num(r)}!}}{{{num(r)}!{num(r)}!}}", f"P(A)=\\frac{{n(A)}}{{n(S)}}=\\frac{{{num(r)}}}{{{num(r)}}}", "n!=n(n-1)(n-2)\\ldots 1"])
def _phys(r):
    u = lambda *x: f"\\mathrm{{{r.choice(x)}}}"
    return r.choice([f"v=\\frac{{d}}{{t}}=\\frac{{{num(r)}}}{{{num(r)}}}={num(r)}{u('m/s', 'km/h')}", f"F=ma={num(r)}\\times {num(r)}={num(r, True)}{u('N')}", f"E_{{k}}=\\frac{{1}}{{2}}mv^{{2}}",
                     f"R_{{eq}}=\\frac{{R_{{1}}R_{{2}}}}{{R_{{1}}+R_{{2}}}}", f"PV=nRT", f"PV=NK_{{B}}T", f"g={num(r)}{u('m/s')}^{{2}}", f"\\frac{{1}}{{R}}=\\frac{{1}}{{R_{{1}}}}+\\frac{{1}}{{R_{{2}}}}", f"I=\\frac{{U}}{{R}}={num(r)}{u('A')}",
                     f"{num(r)}\\times 10^{{{r.choice(['-', ''])}{r.randint(1, 23)}}}{u('m', 'kg', 'C', 'J', 'N')}", "T=2\\pi \\sqrt{\\frac{l}{g}}", "W=F\\cdot d\\cos \\theta", "\\lambda =\\frac{h}{mv}", "x=x_{0}+v_{0}t+\\frac{1}{2}at^{2}", "U=\\frac{3}{2}nRT", "\\eta =1-\\frac{T_{C}}{T_{H}}"])
def _chem(r):
    m = lambda: r.choice(["", "", "2", "3", "4"]) + r.choice(["H_{2}", "O_{2}", "H_{2}O", "CO_{2}", "NaCl", "NaOH", "H_{2}SO_{4}", "CaCO_{3}", "Fe_{2}O_{3}", "HCl", "CH_{4}", "C_{2}H_{5}OH", "NH_{3}", "Cu^{2+}", "SO_{4}^{2-}", "Al", "Mg", "N_{2}"])
    return f"\\mathrm{{{m()}+{m()}\\to {m()}" + (f"+{m()}" if r.random() < 0.6 else "") + "}"
def _trig(r): return r.choice(["\\sin ^{2}x+\\cos ^{2}x=1", "\\sin 2x=2\\sin x\\cos x", f"\\cos {num(r)}^{{\\circ }}=\\frac{{\\sqrt{{{r.choice('23')}}}}}{{2}}", "\\tan x=\\frac{\\sin x}{\\cos x}", f"\\sin \\left({r.choice(V)}+\\frac{{\\pi }}{{{r.choice('23468')}}}\\right)={num(r)}"])
def _complex(r): return f"z={num(r)}{r.choice('+-')}{num(r)}i" if r.random() < 0.6 else f"|z|=\\sqrt{{{num(r)}^{{2}}+{num(r)}^{{2}}}}={num(r)}"


KINDS = [(_eq, 5), (_fun, 4), (_quad, 2), (_lim, 2), (_int, 3), (_sum, 1), (_der, 2), (_delta, 1), (_vec, 1), (_set, 1), (_prob, 1), (_phys, 2), (_chem, 1), (_trig, 1), (_complex, 1), (lambda r: expr(r), 4)]


def formula(r: random.Random) -> str:
    return r.choices([k for k, _ in KINDS], [w for _, w in KINDS])[0](r)
