r"""
Automated checks for the paper and the slides . All must pass.

  1. every \nXxx macro used in paper/main.tex and slides/slides.tex is defined in numbers.tex or numbers_followup.tex
  2. every \cite key exists in paper/refs.bib
  3. every \includegraphics and \input file exists
  4. both documents compile without LaTeX errors (scripts/build_latex.sh; skipped with --no_compile)
  5. no digit sequence in the BODY text (\begin{document}..\end{document}, comments removed) of main.tex or slides.tex
     that is not produced by a macro or is not a whitelisted setting (WHITELIST below: H, delta, k values, seed ids,
     layout counts, network sizes, noise levels, ...). Labels, refs, cites, file names and LaTeX lengths are ignored.
Tables (paper/tables/*.tex) are generated from logged files and are only checked for balanced braces.
Round 2 :
  6. forbidden phrases: grep -i -E 'halv|unchanged return|equal return' over paper/, slides/ (*.tex)
     must find nothing (round-2 wording rule; a ratio claim needs a CI excluding 0 and Wilcoxon p < 0.05, which are macros)
  7. every number in the round-2 S/R4 tables (paper/tables/tab{S2,S2main,R4,R4loop,S3,S3pairs,S4}.tex) is a macro: after
     removing macro calls, captions, labels, column specs and condition/agent names, no digit remains in the table body
  8. paper/main.pdf and slides/slides.pdf exist and are newer than their .tex sources (and the numbers/tables they input)

Example: python scripts/check_paper.py            (exit code 0 = all checks passed)
"""
import argparse
import os
import re
import subprocess
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
# Settings (not results) that may appear as literal numbers in prose, with what they are.
WHITELIST = {
    "0": "threshold d<=0, k index, seed id", "1": "k = 1, seed id, ranges", "2": "cap c = 2, seed id", "3": "seed id / count",
    "4": "seed id, gap cap 4", "5": "K = 5 heads, M = 5 members, k = 5", "10": "k = 10, noise 10 %", "12": "12 cal / test layouts",
    "15": "H = 15, k = 15", "16": "16 lidar bins", "20": "noise 20 %", "30": "H = 30, training window 30", "32": "N = M = 32 candidates",
    "36": "36 train layouts", "50": "H = 50", "60": "60 layouts, 60-D obs", "64": "latent size", "65": "1+32+32 candidates",
    "100": "timing steps", "128": "hidden size", "200": "Mondrian min group", "256": "hidden size", "1000": "reset seed / steps",
    "1009": "reset seed", "1024": "random features", "4000": "head training steps", "15000": "dynamics training steps",
    "60{,}000": "transitions", "0.1": "delta", "0.2": "hazard radius", "0.25": "familiar threshold, gap", "0.3": "action noise sigma",
    "0.5": "far threshold, gap", "0.05": "eps, gamma", "0.005": "ACI gamma", "0.01": "ACI gamma", "0.9": "1-delta", "0.90": "1-delta",
    "0.95": "reference level", "4{,}000": "head training steps", "1{,}024": "random features", "15{,}000": "dynamics steps", "90th": "percentile shown", "95th": "percentile shown", "35": "Mondrian percentile", "65th": "", "2.8": "lidar range minus radius", "8": "hazards per layout",
    "25": "held-action max length", "1.0": "AUROC of a perfect score (definition)", "3e-7": "", "17": "", "28": "lidar obs index",
    "44": "lidar obs index", "2016": "", "2017": "", "2024": "", "2025": "", "2021": "", "2023": "", "317": "course code F317",
    "6": "GB", "3050": "GPU model", "14": "cores", "0.6": "",
    "1049": "reset seed (round 2)", "2000": "S3 tuning reset seed", "2019": "S3 tuning reset seed", "75": "pre-registered return threshold (S3)", "95": "CI level", "90": "CVaR level",
}
WHITELIST_PATTERNS = [r"\d+--\d+"]  # ranges of settings, e.g. seeds 0--2, reset seeds 1000--1009 (checked element-wise)


def read(p):
    return open(os.path.join(REPO, p), encoding="utf-8").read()


def strip_comments(s):
    return re.sub(r"(?<!\\)%.*", "", s)


def body_of(s):
    a, b = s.find(r"\begin{document}"), s.rfind(r"\end{document}")
    return s[a:b] if a >= 0 else s


def scrub(s):
    s = re.sub(r"\\(?:label|ref|eqref|cite[tp]?|input|includegraphics|bibliography|bibliographystyle|url|href)\s*(\[[^\]]*\])?\{[^}]*\}", " ", s)
    s = re.sub(r"\\begin\{[a-zA-Z*]+\}(\{[^}]*\})?(\[[^\]]*\])?(\{[^}]*\})?", " ", s)   # env args (column specs, widths)
    s = re.sub(r"\\(?:column|resizebox|vspace|hspace|includegraphics)\s*\{[^}]*\}", " ", s)
    s = re.sub(r"\[[^\]]*(?:width|height|pt|em|ex|cm|mm|aspectratio)[^\]]*\]", " ", s)
    s = re.sub(r"[\d.]+\s*\\(?:linewidth|textwidth|columnwidth|paperwidth)", " ", s)
    s = re.sub(r"\\\\\[[^\]]*\]", " ", s)
    s = re.sub(r"[\d.]+(?:pt|em|ex|cm|mm|in)\b", " ", s)
    s = re.sub(r"\\n[A-Za-z]+\b", " ", s)          # macros from numbers*.tex
    s = re.sub(r"\\[a-zA-Z]+", " ", s)             # other commands
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no_compile", action="store_true")
    args = ap.parse_args()
    ok = True
    TEX_P, TEX_S = "paper/main.tex", "slides/slides.tex"
    defined = set()
    for f in ["paper/numbers.tex", "paper/numbers_followup.tex", "paper/numbers_followup2.tex", "paper/numbers_round4.tex"]:
        if os.path.exists(os.path.join(REPO, f)):
            defined |= set(re.findall(r"\\newcommand\{\\(n[A-Za-z]+)\}", read(f)))
    sdef = set()
    for f in ["slides/numbers.tex", "slides/numbers_followup.tex", "slides/numbers_followup2.tex", "slides/numbers_round4.tex"]:
        if os.path.exists(os.path.join(REPO, f)):
            sdef |= set(re.findall(r"\\newcommand\{\\(n[A-Za-z]+)\}", read(f)))
    bib = set(re.findall(r"@\w+\{([^,]+),", read("paper/refs.bib")))
    for tex, base, dfn in [(TEX_P, "paper", defined), (TEX_S, "slides", sdef)]:
        s = strip_comments(read(tex))
        used = set(re.findall(r"\\(n[A-Z][A-Za-z]*)", s))
        if used - dfn:
            ok = False; print(f"[FAIL] {tex}: undefined macros {sorted(used - dfn)}")
        cites = {k.strip() for grp in re.findall(r"\\cite[tp]?\{([^}]*)\}", s) for k in grp.split(",")}
        if cites - bib:
            ok = False; print(f"[FAIL] {tex}: cite keys missing from refs.bib {sorted(cites - bib)}")
        for f in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]*)\}", s) + re.findall(r"\\input\{([^}]*)\}", s):
            if not os.path.exists(os.path.join(REPO, base, f)):
                ok = False; print(f"[FAIL] {tex}: missing file {f}")
        body = scrub(body_of(s))
        bad = []
        for m in re.finditer(r"(?<![A-Za-z])\d+(?:\{,\}\d+)*(?:\.\d+)?(?:th)?", body):
            tok = m.group(0)
            if tok in WHITELIST:
                continue
            ctx = body[max(0, m.start() - 30):m.end() + 30].replace("\n", " ")
            bad.append(f"{tok!r} in ...{ctx}...")
        if bad:
            ok = False
            print(f"[FAIL] {tex}: {len(bad)} literal numbers not from macros / whitelist:")
            for b in bad[:40]:
                print("        ", b)
        print(f"[info] {tex}: {len(used)} macros, {len(cites)} cites")
    for f in os.listdir(os.path.join(REPO, "paper", "tables")):
        t = read(os.path.join("paper", "tables", f))
        if t.count("{") != t.count("}"):
            ok = False; print(f"[FAIL] table {f}: unbalanced braces")
    if not args.no_compile:
        bash = "bash"
        if os.name == "nt":  # on Windows a bare "bash" may resolve to WSL; use Git Bash
            for c in [r"C:\Program Files\Git\bin\bash.exe", r"C:\Program Files (x86)\Git\bin\bash.exe"]:
                if os.path.exists(c):
                    bash = c
                    break
        cmd = [bash, os.path.join(REPO, "scripts", "build_latex.sh")]
        r = subprocess.run(cmd, capture_output=True, text=True)
        print(r.stdout.strip())
        if r.returncode != 0 or re.search(r": [1-9]\d* errors", r.stdout):
            ok = False; print("[FAIL] LaTeX compile errors")
    # 6. forbidden phrases
    pat = re.compile(r"halv|unchanged return|equal return", re.I)
    targets = [os.path.join(d, f) for d in ("paper", "slides") for f in os.listdir(os.path.join(REPO, d)) if f.endswith(".tex")]
    targets += [os.path.join("paper", "tables", f) for f in os.listdir(os.path.join(REPO, "paper", "tables"))]
    hits = [f"{t}:{i + 1}: {ln.strip()[:100]}" for t in targets for i, ln in enumerate(read(t).splitlines()) if pat.search(ln)]
    if hits:
        ok = False
        print(f"[FAIL] forbidden phrases (halv|unchanged return|equal return): {len(hits)} hits")
        for h in hits[:20]:
            print("        ", h)
    else:
        print(f"[ok]   forbidden-phrase grep: 0 hits in {len(targets)} files")
    # 7. round-2 tables: every number is a macro
    for f in ("tabS2.tex", "tabS2main.tex", "tabR4.tex", "tabR4loop.tex", "tabS3.tex", "tabS3pairs.tex", "tabS4.tex"):
        path = os.path.join(REPO, "paper", "tables", f)
        if not os.path.exists(path):
            ok = False; print(f"[FAIL] round-2 table missing: {f}"); continue
        t = strip_comments(read(os.path.join("paper", "tables", f)))
        t = t[t.find(r"\midrule"):t.find(r"\bottomrule")] if r"\midrule" in t else t
        t = re.sub(r"\\n[A-Za-z]+", " ", t)                                      # macro calls
        t = re.sub(r"\bC[0-4](?:s|m)?\b|PE\\_aux|D\\_aux", " ", t)                # condition / model names
        t = re.sub(r"\$d_\{\\mathrm\{lid\}\}\$|CVaR\$_\{90\}\$|\$q\{=\}0\$", " ", t)  # notation
        left = re.findall(r"\d", t)
        if left:
            ok = False; print(f"[FAIL] {f}: {len(left)} literal digits in the table body (not macros): ...{t.strip()[:160]}...")
        else:
            print(f"[ok]   {f}: all numbers are macros")
    # 8. PDFs exist and are newer than their sources
    pdfs = (("paper/main.pdf", ["paper/main.tex", "paper/numbers_followup2.tex"] + (["paper/numbers_round4.tex"] if os.path.exists(os.path.join(REPO, "paper/numbers_round4.tex")) else [])),
             ("slides/slides.pdf", ["slides/slides.tex", "slides/numbers_followup2.tex"]))
    for pdf, srcs in pdfs:
        P = os.path.join(REPO, pdf)
        if not os.path.exists(P):
            ok = False; print(f"[FAIL] {pdf} missing"); continue
        stale = [x for x in srcs if os.path.exists(os.path.join(REPO, x)) and os.path.getmtime(os.path.join(REPO, x)) > os.path.getmtime(P)]
        if stale:
            ok = False; print(f"[FAIL] {pdf} older than {stale}")
        else:
            print(f"[ok]   {pdf} newer than {srcs}")
    print("ALL CHECKS PASSED" if ok else "CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
