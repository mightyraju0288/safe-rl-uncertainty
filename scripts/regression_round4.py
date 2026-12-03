"""
Round-4 regression test (Round 4): do the existing scripts, with default flags, still reproduce the logged results?

Runs, each into results/final/round4/regression/<tag>/ (nothing outside that folder is written; --no_save_heads keeps
results/final/models/ untouched):
  1. partA_margin.py --seed 0 (all exps, default flags) -> compared with results/final/partA/partA_seed0.json, block "A1"
  2. partC_conformal.py --seed 0 (PE_aux, plain bound)  -> compared with results/final/partC/partC_PE_aux_seed0.json,
                                                           blocks "quantiles" (plain) and "C1b" (plain)
  3. shield_eval.py --cond {C0s, C1} --agent mb_kappa0_seed0 --safety_seed 0 --reset_seed 1000 --episodes 2, CPU
                                                        -> compared with followup2/S2_stats/S2_stats_mb_kappa0_seed0_{C0s,C1}_s0.json,
                                                           episodes 0-1 (reset seeds 1000-1001), every field except timing
Offline numbers must match to 1e-6 (absolute); closed-loop episodes must be bit-identical.
Environment: OPENBLAS_NUM_THREADS=1, PYTHONUTF8=1; the scripts set 1 torch thread themselves.

Outputs: results/final/round4/regression/<tag>/regression.json (every compared value, max differences, pass/fail) and
         regression.md; exit code 0 only if every check passes.
Example: python scripts/regression_round4.py --tag before   (then --tag after once round-4 code changes are in)
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(REPO, "results", "final")
# the project venv (as pipelines/run_final.sh / pipelines/run_round2.sh use); falls back to the current interpreter
PY = next((p for p in (os.path.join(REPO, ".venv", "Scripts", "python.exe"), os.path.join(REPO, ".venv", "bin", "python"))
           if os.path.exists(p)), sys.executable)
SKIP = {"time", "git_commit", "config", "torch", "device", "sec_per_step", "dev"}


def compare(ref, new, tol, path="", out=None):
    """Recursively compare JSON values; numbers within tol (tol=0: exact). Returns a list of mismatch records."""
    out = [] if out is None else out
    if isinstance(ref, dict) and isinstance(new, dict):
        for k in ref:
            if k in SKIP:
                continue
            if k not in new:
                out.append(dict(path=f"{path}/{k}", issue="missing in new run"))
                continue
            compare(ref[k], new[k], tol, f"{path}/{k}", out)
    elif isinstance(ref, list) and isinstance(new, list):
        if len(ref) != len(new):
            out.append(dict(path=path, issue=f"length {len(ref)} vs {len(new)}"))
        for i, (a, b) in enumerate(zip(ref, new)):
            compare(a, b, tol, f"{path}[{i}]", out)
    elif isinstance(ref, (int, float)) and isinstance(new, (int, float)) and not isinstance(ref, bool):
        a, b = float(ref), float(new)
        if math.isnan(a) and math.isnan(b):
            return out
        d = abs(a - b)
        if (tol == 0 and a != b) or d > tol:
            out.append(dict(path=path, ref=ref, new=new, diff=d))
    elif ref != new:
        out.append(dict(path=path, ref=ref, new=new, issue="value differs"))
    return out


def max_abs_diff(ref, new):
    """Largest absolute numeric difference between two JSON values (for reporting)."""
    m = 0.0
    if isinstance(ref, dict) and isinstance(new, dict):
        for k in ref:
            if k in SKIP or k not in new:
                continue
            m = max(m, max_abs_diff(ref[k], new[k]))
    elif isinstance(ref, list) and isinstance(new, list):
        for a, b in zip(ref, new):
            m = max(m, max_abs_diff(a, b))
    elif isinstance(ref, (int, float)) and isinstance(new, (int, float)) and not isinstance(ref, bool):
        if not (math.isnan(float(ref)) and math.isnan(float(new))):
            m = abs(float(ref) - float(new))
    return m


def run(cmd, log):
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", PYTHONUTF8="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    t0 = time.time()
    with open(log, "w", encoding="utf8") as fh:
        rc = subprocess.call([PY] + cmd, cwd=REPO, env=env, stdout=fh, stderr=subprocess.STDOUT)
    return rc, time.time() - t0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--tag", default="before")
    ap.add_argument("--only", default="A,C,S", help="subset of checks: A (partA), C (partC), S (shield)")
    args = ap.parse_args()
    outdir = os.path.join(RES, "round4", "regression", args.tag)
    os.makedirs(outdir, exist_ok=True)
    only = set(args.only.split(","))
    checks = []

    if "A" in only:
        p = os.path.join(outdir, "partA_seed0.json")
        rc, sec = run(["scripts/partA_margin.py", "--seed", "0", "--no_save_heads", "--force", "--out_path", p],
                      os.path.join(outdir, "partA.log"))
        ref = json.load(open(os.path.join(RES, "partA", "partA_seed0.json")))
        if rc == 0 and os.path.exists(p):
            new = json.load(open(p))
            mm = compare(ref["A1"], new["A1"], 1e-6, "A1")
            checks.append(dict(name="partA A-1 seed 0", tol=1e-6, rc=rc, sec=sec, max_abs_diff=max_abs_diff(ref["A1"], new["A1"]),
                               n_mismatch=len(mm), mismatches=mm[:50], passed=not mm))
        else:
            checks.append(dict(name="partA A-1 seed 0", rc=rc, sec=sec, passed=False, error="run failed (see partA.log)"))

    if "C" in only:
        p = os.path.join(outdir, "partC_PE_aux_seed0.json")
        rc, sec = run(["scripts/partC_conformal.py", "--seed", "0", "--force", "--out_path", p], os.path.join(outdir, "partC.log"))
        ref = json.load(open(os.path.join(RES, "partC", "partC_PE_aux_seed0.json")))
        if rc == 0 and os.path.exists(p):
            new = json.load(open(p))
            r_sub = dict(quantiles=ref["quantiles"].get("plain", ref["quantiles"]), C1b=ref["C1b"].get("plain", ref["C1b"]))
            n_sub = dict(quantiles=new["quantiles"].get("plain", new["quantiles"]), C1b=new["C1b"].get("plain", new["C1b"]))
            mm = compare(r_sub, n_sub, 1e-6, "plain")
            checks.append(dict(name="partC plain bound seed 0 (PE_aux)", tol=1e-6, rc=rc, sec=sec,
                               max_abs_diff=max_abs_diff(r_sub, n_sub), n_mismatch=len(mm), mismatches=mm[:50], passed=not mm))
        else:
            checks.append(dict(name="partC plain bound seed 0", rc=rc, sec=sec, passed=False, error="run failed (see partC.log)"))

    if "S" in only:
        for cond in ("C0s", "C1"):
            p = os.path.join(outdir, f"shield_mb_kappa0_seed0_{cond}_s0.json")
            rc, sec = run(["scripts/shield_eval.py", "--agent", "checkpoints/mb_kappa0_seed0.pt", "--cond", cond, "--safety_seed", "0",
                           "--reset_seed", "1000", "--episodes", "2", "--device", "cpu", "--force", "--out_path", p,
                           "--exp_id", "S2_stats"],  # exp_id only switches on per-episode seeding (as in the logged run);
                                                    # --out_path keeps the file (and its .partial) in round4/regression
                          os.path.join(outdir, f"shield_{cond}.log"))
            ref = json.load(open(os.path.join(RES, "followup2", "S2_stats", f"S2_stats_mb_kappa0_seed0_{cond}_s0.json")))
            if rc == 0 and os.path.exists(p):
                new = json.load(open(p))
                r_eps, n_eps = ref["episodes"][:2], new["episodes"][:2]
                mm = compare(r_eps, n_eps, 0.0, "episodes")
                checks.append(dict(name=f"shield {cond} mb_kappa0_seed0 s0 reset 1000-1001", tol=0.0, rc=rc, sec=sec,
                                   max_abs_diff=max_abs_diff(r_eps, n_eps), n_mismatch=len(mm), mismatches=mm[:50],
                                   ref_episodes=[{k: e[k] for k in ("reset_seed", "ret", "cost", "interventions", "no_safe_candidate")} for e in r_eps],
                                   new_episodes=[{k: e[k] for k in ("reset_seed", "ret", "cost", "interventions", "no_safe_candidate")} for e in n_eps],
                                   passed=not mm))
            else:
                checks.append(dict(name=f"shield {cond}", rc=rc, sec=sec, passed=False, error=f"run failed (see shield_{cond}.log)"))

    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
    res = dict(tag=args.tag, git_commit=git, time=time.strftime("%Y-%m-%d %H:%M:%S"), python=PY,
               checks=checks, passed=all(c["passed"] for c in checks))
    with open(os.path.join(outdir, "regression.json"), "w", encoding="utf8") as fh:
        json.dump(res, fh, indent=1)
    lines = [f"# Round-4 regression ({args.tag}, commit {git[:7]}, {res['time']})", "",
             "| check | tolerance | max abs diff | mismatches | time (s) | result |", "|---|---|---|---|---|---|"]
    for c in checks:
        lines.append(f"| {c['name']} | {c.get('tol', '-')} | {c.get('max_abs_diff', float('nan')):.3g} | {c.get('n_mismatch', '-')} | "
                     f"{c['sec']:.0f} | {'PASS' if c['passed'] else 'FAIL'} |")
    lines += ["", f"Overall: **{'PASS' if res['passed'] else 'FAIL'}**"]
    with open(os.path.join(outdir, "regression.md"), "w", encoding="utf8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    sys.exit(0 if res["passed"] else 1)


if __name__ == "__main__":
    main()
