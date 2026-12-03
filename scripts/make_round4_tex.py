"""
Round 4: LaTeX number macros and tables for the paper and the slides, generated from logged files only.

Question: what Round-4 numbers do paper/main.tex and slides/slides.tex quote? (No number is typed by hand: check_paper.py
fails on literal numbers in the body text.)
Inputs (read only): results/final/round4/summary_round4.json (scripts/summarize_round4.py), results/final/round4/R4A_why.json
(scripts/r4a_why.py), results/final/round4/R4A_backup/backup_measure.json.
Outputs (new files only; earlier numbers*.tex / tables are never touched):
  paper/numbers_round4.tex, slides/numbers_round4.tex  (macros \nRF...)
  paper/tables/tabR4_main.tex      R4-A arms (cost, return, no-certified-plan rate, contacts on recovery steps)
  paper/tables/tabR4_tests.tex     R4-A paired tests (C5 / C6 vs C0s and vs the plain shield), Holm
  paper/tables/tabR4_why.tex       why C5 lowers cost: episodes with / without a certificate
  paper/tables/tabR4_more.tex      closed-loop tests of C7-C11 and C9L (full run where all 15 files exist, else reduced) and the
                                   R4-G arms, with Holm p (replaces tabR4_prelim.tex, which is no longer written: it stays on disk as
                                   the record of the reduced run)
Example: .venv/Scripts/python.exe scripts/make_round4_tex.py
"""
import json
import math
import os

import final_common as fc

R4 = os.path.join(fc.RES, "round4")
PAPER, SLIDES = os.path.join(fc.REPO, "paper"), os.path.join(fc.REPO, "slides")
NOT_RUN = r"\textit{not run}"


def f(x, d=2, sign=False):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return r"\textit{n/a}"
    return f"{x:+.{d}f}" if sign else f"{x:.{d}f}"


def pc(x, d=1):
    return r"\textit{n/a}" if x is None else f"{100 * x:.{d}f}\\%"


def pv(p):
    if p is None:
        return r"\textit{n/a}"
    if p >= 0.001:
        return f"{p:.3f}" if p < 0.1 else f"{p:.2f}"
    m, e = f"{p:.1e}".split("e")
    return f"{m}\\times 10^{{{int(e)}}}"


def ci(b, d=2, key="mean_diff_ci"):
    return f"[{f(b[key][0], d, True)}, {f(b[key][1], d, True)}]"


def main():
    S = json.load(open(os.path.join(R4, "summary_round4.json")))
    W = json.load(open(os.path.join(R4, "R4A_why.json")))
    bm = json.load(open(os.path.join(R4, "R4A_backup", "backup_measure.json")))
    holm = {h["test"]: h for h in S["holm"]}
    M = {}

    def m(name, val):
        assert name.startswith("nRF") and name[3:].isalpha(), name
        M[name] = val

    G = {"mid": "Mid", "ctl": "Ctl"}
    CW = {"C0s": "Czs", "C1": "Cone", "C3": "Cthree", "C5": "Cfive", "C6": "Csix"}
    for g, gn in G.items():
        for c in ("C0s", "C1", "C3", "C5", "C6"):
            r = S[g][f"arm_{c}"]
            m(f"nRF{gn}{CW[c]}Cost", f(r["mean_cost"])); m(f"nRF{gn}{CW[c]}Ret", f(r["mean_return"]))
            m(f"nRF{gn}{CW[c]}NoCert", pc(r["no_cert_rate"])); m(f"nRF{gn}{CW[c]}Eps", str(r["n_episodes"]))
        for cond, plain in (("C5", "C1"), ("C6", "C3")):
            R = S[g][cond]
            for lab, b, key in (("Czs", R["A3_cost_vs_C0s"], f"{g}|{cond} cost vs C0s"),
                                (CW[plain], R["A3_cost_vs_plain"], f"{g}|{cond} cost vs {plain}"),
                                ("NoCertPlain", R["A1_no_cert_vs_plain"], f"{g}|{cond} no-cert vs {plain}")):
                d = 3 if lab == "NoCertPlain" else 2
                pre = f"nRF{gn}{CW[cond]}Vs{lab}"
                m(pre + "Mean", f(b["mean_diff"], d, True)); m(pre + "CI", ci(b, d)); m(pre + "P", f"${pv(b['wilcoxon_p'])}$")
                m(pre + "Holm", f"${pv(holm[key]['p_holm'])}$"); m(pre + "Pairs", str(b["n_pairs"]))
                m(pre + "Ret", f(b["return_diff"], 2, True)); m(pre + "RetCI", ci(b, 2, "return_diff_ci"))
            a2 = R["A2"]
            m(f"nRF{gn}{CW[cond]}CertRate", f(a2["rate"], 5)); m(f"nRF{gn}{CW[cond]}CertUpper", f(a2["upper95"], 5))
            m(f"nRF{gn}{CW[cond]}CertInclCommitted", f(a2["rate_incl_committed"], 5))
            b1 = R["B1"]
            m(f"nRF{gn}{CW[cond]}BreakRate", pc(b1["rf_break_rate"]))
            br = b1["rf_checks"] - b1["rf_classes"]["kept"]
            m(f"nRF{gn}{CW[cond]}BreakTerminal", pc(b1["rf_classes"]["terminal"] / max(br, 1)))
            b2 = R["B2"]
            m(f"nRF{gn}{CW[cond]}PAnyCert", f(b2["p_any_contact_certified"], 3)); m(f"nRF{gn}{CW[cond]}UnionBound", f(b2["mean_union_bound"], 3))
            o = R["onset"]
            m(f"nRF{gn}{CW[cond]}Never", pc(o["share_never_certified"])); m(f"nRF{gn}{CW[cond]}NeverContacts", pc(o["share_all_contacts_in_never"]))
            m(f"nRF{gn}{CW[cond]}NeverCost", f(o["mean_cost_never_certified"], 1)); m(f"nRF{gn}{CW[cond]}CertEpCost", f(o["mean_cost_certified_episodes"], 1))
            m(f"nRF{gn}{CW[cond]}RecShare", pc(S[g][f"arm_{cond}"]["share_contacts_recovery"]))
            m(f"nRF{gn}{CW[cond]}RecRate", pc(S[g][f"arm_{cond}"]["recovery_rate"]))
    m("nRFESeedsCal", "2000--2009"); m("nRFESeedsTest", "2100--2109")
    m("nRFAlphaRet", f(S["mid"]["C5"]["alpha"], 4)); m("nRFHtot", str(S["mid"]["C5"]["H_tot"]))
    m("nRFNCal", str(S["mid"]["C5"]["B2"]["n_cal_windows"])); m("nRFNNeeded", str(S["mid"]["C5"]["B2"]["n_needed_alpha_delta_over_T"]))
    # ranges over the four (group x condition) arms, for the abstract / honest list
    arms = [(g, c) for g in G for c in ("C5", "C6")]
    br = [S[g][c]["B1"]["rf_break_rate"] for g, c in arms]
    nv = [S[g][c]["onset"]["share_never_certified"] for g, c in arms]
    nc = [S[g][c]["onset"]["share_all_contacts_in_never"] for g, c in arms]
    m("nRFBreakMin", pc(min(br))); m("nRFBreakMax", pc(max(br)))
    m("nRFNeverMin", pc(min(nv))); m("nRFNeverMax", pc(max(nv))); m("nRFNeverContMin", pc(min(nc))); m("nRFNeverContMax", pc(max(nc)))
    cls = {}
    for g, c in arms:
        for k, v in S[g][c]["B1"]["rf_classes"].items():
            cls[k] = cls.get(k, 0) + v
    nbr = sum(cls.values()) - cls["kept"]
    m("nRFBreakTerminalAll", pc(cls["terminal"] / nbr)); m("nRFBreakModelAll", pc(cls["model_shift"] / nbr))
    rd = S["recovery_diagnosis_round2"]
    sh = [rd[c]["share_contacts_recovery"] for c in rd]
    m("nRFRecDiagMin", pc(min(sh))); m("nRFRecDiagMax", pc(max(sh)))
    nc2 = [rd[c]["no_cert_rate"] for c in rd]
    m("nRFRecNoCertMin", pc(min(nc2))); m("nRFRecNoCertMax", pc(max(nc2)))
    # backup
    m("nRFHb", str(bm["H_b"])); m("nRFRres", f(bm["r_res"], 3))
    B = S["backup"]
    m("nRFStopMax", str(B["max_stop_steps"])); m("nRFStopDist", f(B["max_stop_distance"], 3)); m("nRFStopRuns", str(B["n_runs"]))
    # why
    for g, gn in G.items():
        for cls_, cn in (("certified", "Cert"), ("never_certified", "Never"), ("all", "All")):
            b = W[g][cls_]
            pre = f"nRFWhy{gn}{cn}"
            m(pre + "N", str(b["n_episodes"])); m(pre + "CostFive", f(b["cost_C5"])); m(pre + "CostOne", f(b["cost_C1"]))
            m(pre + "CostZero", f(b["cost_C0s"])); m(pre + "D", f(b["d_C5_C0s"], 2, True)); m(pre + "DCI", ci(b, 2, "d_C5_C0s_ci"))
            m(pre + "RetFive", f(b["ret_C5"])); m(pre + "RetZero", f(b["ret_C0s"]))
        m(f"nRFWhy{gn}ShareCert", pc(W[g]["share_of_reduction_vs_C0s_from_certified_episodes"]))
        a = W[g]["all"]
        m(f"nRFWhy{gn}RecContFive", f(a["C5_contacts_per_recovery_step"], 4)); m(f"nRFWhy{gn}IntContOne", f(a["C1_contacts_per_intervention_step"], 4))
        m(f"nRFWhy{gn}CertRecRate", pc(W[g]["certified"]["C5_recovery_rate"]))
    # R4-E (offline)
    E = S.get("R4E", {}).get("analysis")
    if E and E.get("pooled"):
        P = E["pooled"]
        m("nRFEAlpha", f(E["alpha"], 4))
        for key, nm in (("miss_sel_qplain_all", "SelPlain"), ("miss_rnd_qplain_all", "RndPlain"), ("miss_sel_qsel_all", "SelSel"),
                        ("miss_sel_qplain_recovery", "SelPlainRec"), ("miss_sel_qsel_recovery", "SelSelRec"),
                        ("miss_act_qplain_all", "ActPlain")):
            z = P.get(key)
            m(f"nRFE{nm}", f(z["rate"], 4) if z and z["n"] else r"\textit{n/a}")
            m(f"nRFE{nm}CI", f"[{f(z['ci'][0], 4)}, {f(z['ci'][1], 4)}]" if z and z["n"] else "")
        m("nRFEProbes", str(sum(R["n_test_probes"] for R in E["per_seed"].values())))
        m("nRFECalProbes", str(sum(R["n_cal_probes"] for R in E["per_seed"].values())))
    # R4-G
    Gg = S.get("R4G", {})
    if Gg.get("epsilon"):
        m("nRFGEps", f(Gg["epsilon"]["epsilon"], 1)); m("nRFGBme", f(Gg["epsilon"]["b_minus_eps"], 1)); m("nRFGEpsN", str(Gg["epsilon"]["n"]))
    for arm, an in (("b", "B"), ("bme", "Bme"), ("hand", "Hand")):
        A = Gg.get("arms", {}).get(arm)
        m(f"nRFG{an}Cost", f(A["mean_cost"]) if A else NOT_RUN)
        m(f"nRFG{an}CostCI", f"[{f(A['mean_cost_ci'][0])}, {f(A['mean_cost_ci'][1])}]" if A else "")
        m(f"nRFG{an}CostHat", f(A["mean_cost_hat"]) if A else NOT_RUN)
        m(f"nRFG{an}Cov", f(A["coverage_eps"], 3) if A and A["coverage_eps"] is not None else r"\textit{n/a}")
        m(f"nRFG{an}Ret", f(A["mean_return"]) if A else NOT_RUN)
        m(f"nRFG{an}N", str(A["n"]) if A else "0")
    # R4-D / R4-C / R4-I offline
    D = S.get("R4D", {}).get("critic", {})
    if D:
        au = [c["auroc_test"] for c in D.values()]
        m("nRFDAurocMin", f(min(au), 3)); m("nRFDAurocMax", f(max(au), 3))
        sw = [c["switch_rate_test"] for c in D.values()]
        m("nRFDSwitchMin", pc(min(sw))); m("nRFDSwitchMax", pc(max(sw)))
        m("nRFDEpsMax", f(max(c["eps_risk"] for c in D.values()), 4))
    if E and E.get("per_seed"):
        d = [R["sel_minus_rnd_qplain"] for R in E["per_seed"].values()]
        m("nRFESelMinusRndPos", str(sum(x["ci"][0] > 0 for x in d))); m("nRFESeeds", str(len(d)))
    Ab = S.get("R4G", {}).get("arms", {}).get("b")
    if Ab:
        m("nRFGBShareLeB", pc(Ab["share_cost_le_b"]))
    Cl = S.get("R4C", {}).get("classifier")
    if Cl:
        m("nRFCTau", f(Cl["tau"], 6)); m("nRFCFalseSafe", f(Cl["false_safe_test"], 4) if Cl["false_safe_test"] is not None else r"\textit{n/a}")
        m("nRFCTrueSafe", f(Cl["true_safe_test"], 3)); m("nRFCRetRate", pc(Cl["returnable_rate"]["test"]))
    I = S.get("R4I", {})
    if I.get("pooled"):
        m("nRFICovRand", f(I["pooled"]["cov_random"], 4)); m("nRFICovRandCI", f"[{f(I['pooled']['cov_random_ci'][0], 4)}, {f(I['pooled']['cov_random_ci'][1], 4)}]")
        m("nRFICovAgent", f(I["pooled"]["cov_agent"], 4)); m("nRFITarget", f(1 - I["alpha"], 4))
    # closed-loop macros of C7-C11 / C9L: nRFP{cond}{group}Vs{base}{Mean,CI,N,P,Holm,Ret,Run}
    # (full run where all 15 files of the group exist, else the reduced run; Run says which)
    HB = {h["test"]: h for h in S["holm"]}

    def holm_p(g, name, b):
        h = HB.get(f"{g}|{name}" + (" [preliminary, reduced]" if b.get("preliminary_reduced") else ""))
        return h["p_holm"] if h else None
    L9 = S.get("R4C", {}).get("C9L", {})
    pre_b = {("Eleven", "Cone"): ("C11 cost vs C1", lambda g: S["R4E"][g]["vs_C1"]),
             ("Eleven", "Czs"): ("C11 cost vs C0s", lambda g: S["R4E"][g]["vs_C0s"]),
             ("Eight", "Cone"): ("C8 cost vs C1", lambda g: S["R4D"][g]["C8_vs_C1"]),
             ("Eight", "Czs"): ("C8 cost vs C0s", lambda g: S["R4D"][g]["C8_vs_C0s"]),
             ("Seven", "Czs"): ("C7 cost vs C0s", lambda g: S["R4D"][g]["C7_vs_C0s"]),
             ("Nine", "Cfive"): ("C9 cost vs C5", lambda g: S["R4C"][g]["cost_vs_C5"]),
             ("Nine", "Czs"): ("C9 cost vs C0s", lambda g: S["R4C"][g]["cost_vs_C0s"]),
             ("NineL", "Cfive"): ("C9L cost vs C5", lambda g: L9[g]["cost_vs_C5"]),
             ("NineL", "Czs"): ("C9L cost vs C0s", lambda g: L9[g]["cost_vs_C0s"]),
             ("NineL", "NoCertCfive"): ("C9L no-cert vs C5", lambda g: L9[g]["nocert_vs_C5"]),
             ("Ten", "Cone"): ("C10 cost vs C1", lambda g: S["R4I"][g]["vs_C1"]),
             ("Ten", "Czs"): ("C10 cost vs C0s", lambda g: S["R4I"][g]["vs_C0s"])}
    for (cn, bn), (tname, get) in pre_b.items():
        for g, gn in G.items():
            try:
                b = get(g)
            except KeyError:
                b = None
            pre = f"nRFP{cn}{gn}Vs{bn}"
            d = 3 if "NoCert" in bn else 2
            m(pre + "Mean", f(b["mean_diff"], d, True) if b else NOT_RUN)
            m(pre + "CI", ci(b, d) if b else "")
            m(pre + "N", str(b["n_pairs"]) if b else "0")
            m(pre + "P", pv(b["wilcoxon_p"]) if b else "")
            hp = holm_p(g, tname, b) if b else None
            m(pre + "Holm", pv(hp) if hp is not None else "")
            m(pre + "Ret", f(b["return_diff"], 2, True) if b else "")
            m(pre + "Run", ("reduced" if b.get("preliminary_reduced") else "full") if b else "not run")
    # C9L (Amendment R4-C): classifier on the logit scale, certification and C-2 per group
    ClL = L9.get("classifier")
    if ClL:
        m("nRFCLTau", f(ClL["tau"], 2)); m("nRFCLFalseSafe", f(ClL["false_safe_test"], 3)); m("nRFCLTrueSafe", f(ClL["true_safe_test"], 4))
        m("nRFCLAccepted", f(ClL["accepted_test"], 4)); m("nRFCLNNeg", str(ClL["n_cal_nonreturnable"]))
        if L9.get("mid", {}).get("C2"):
            m("nRFCLAlpha", f(L9["mid"]["C2"]["alpha"], 4))
    for g, gn in G.items():
        X = L9.get(g)
        if X and X.get("arm"):
            m(f"nRFCL{gn}Never", pc(X["onset_C9L"]["share_never_certified"])); m(f"nRFCL{gn}NeverFive", pc(X["onset_C5"]["share_never_certified"]))
            m(f"nRFCL{gn}CertRate", f(X["C2"]["rate"], 5)); m(f"nRFCL{gn}CertX", str(int(X["C2"]["x"]))); m(f"nRFCL{gn}CertN", str(int(X["C2"]["n"])))
            m(f"nRFCL{gn}NoCert", pc(X["arm"]["no_cert_rate"])); m(f"nRFCL{gn}Cost", f(X["arm"]["mean_cost"])); m(f"nRFCL{gn}Ret", f(X["arm"]["mean_return"]))
    # ---------------- tables
    T = os.path.join(PAPER, "tables")
    rows = []
    for g, title in (("mid", "midsem agents"), ("ctl", "scripted controller")):
        rows.append(rf"\multicolumn{{6}}{{l}}{{\emph{{{title}}}}}\\")
        for c, desc in (("C0s", "shadow baseline"), ("C1", "head, plain"), ("C3", "$d_{\\mathrm{lid}}$, plain"),
                        ("C5", "head, returnable"), ("C6", "$d_{\\mathrm{lid}}$, returnable")):
            r = S[g][f"arm_{c}"]
            rows.append(f"{c} ({desc}) & {r['n_episodes']} & {f(r['mean_cost'])} & {f(r['mean_return'])} & {pc(r['no_cert_rate'])} & "
                        f"{pc(r['share_contacts_recovery']) if c != 'C0s' else '--'}\\\\")
    write(T, "tabR4_main.tex", r"""\begin{table}[t]\centering\small
\caption{Round 4, R4-A (full run: safety seeds 0--2, reset seeds 1000--1049): returnable shields C5/C6 vs the Round-2 arms on the
same episodes. Last column: share of contacts on recovery steps (no certified plan; for C1/C3 intervention steps).}\label{tab:R4main}
\begin{tabular}{lrrrrr}\toprule
arm & episodes & mean cost & return & no certified plan & contacts on recovery\\\midrule
""" + "\n".join(rows) + "\n\\bottomrule\\end{tabular}\\end{table}\n")
    rows = []
    for h in S["holm"]:
        if not any(x in h["test"] for x in ("C5", "C6")) or "C9" in h["test"]:
            continue
        rows.append(f"{h['test'].replace('|', ' ').replace('mid', 'midsem').replace('ctl', 'controller')} & {f(h['mean_diff'], 3, True)} "
                    f"[{f(h['ci'][0], 3, True)}, {f(h['ci'][1], 3, True)}] & ${pv(h['p'])}$ & ${pv(h['p_holm'])}$ & {h['direction']} & "
                    f"{'yes' if h['supported_holm'] else 'no'}\\\\")
    write(T, "tabR4_tests.tex", r"""\begin{table}[t]\centering\small
\caption{Round 4, R4-A paired tests (pairs = agent $\times$ reset seed, safety seeds averaged within a pair). Significant (Holm) =
CI of the mean paired difference excludes 0, Wilcoxon $p<0.05$ and Holm-adjusted $p<0.05$ over all Round-4 tests.}\label{tab:R4tests}
\resizebox{\linewidth}{!}{\begin{tabular}{lrrrll}\toprule
test (treatment $-$ baseline) & mean diff [95\% CI] & $p$ & $p$ (Holm) & direction & significant (Holm)\\\midrule
""" + "\n".join(rows) + "\n\\bottomrule\\end{tabular}}\\end{table}\n")
    rows = []
    for g, title in (("mid", "midsem agents"), ("ctl", "scripted controller")):
        for cls_, lab in (("all", "all"), ("certified", "$\\geq 1$ certificate"), ("never_certified", "never certified")):
            b = W[g][cls_]
            rows.append(f"{title if cls_ == 'all' else ''} & {lab} & {b['n_episodes']} & {f(b['cost_C5'])} / {f(b['cost_C1'])} / {f(b['cost_C0s'])} & "
                        f"{f(b['d_C5_C0s'], 2, True)} {ci(b, 2, 'd_C5_C0s_ci')} & {f(b['ret_C5'])} / {f(b['ret_C0s'])}\\\\")
    write(T, "tabR4_why.tex", r"""\begin{table}[t]\centering\small
\caption{Why C5 lowers cost (logged R4-A episodes, no new runs; \texttt{scripts/r4a\_why.py}): episodes split by whether C5 ever
issued a returnable certificate, matched to the same C1 and C0s episodes; bootstrap 95\% CI over episodes.}\label{tab:R4why}
\resizebox{\linewidth}{!}{\begin{tabular}{llrrrr}\toprule
agents & C5 episodes & $n$ & cost C5 / C1 / C0s & C5 $-$ C0s [CI] & return C5 / C0s\\\midrule
""" + "\n".join(rows) + "\n\\bottomrule\\end{tabular}}\\end{table}\n")
    # closed-loop C7-C11, C9L and R4-G arms (tabR4_more.tex; tabR4_prelim.tex is no longer written)
    rows = []
    for cn, lab in (("Eleven", "C11 (C1 + selection-aware $q$)"), ("Eight", "C8 (C1 + risk-critic recovery)"),
                    ("Seven", "C7 (Recovery RL alone)"), ("NineL", "C9L (learned safe set, logit threshold)"),
                    ("Ten", "C10 (agent-data $q$)"), ("Nine", "C9 (degenerate: accepts no state)")):
        for g, gt in (("mid", "midsem"), ("ctl", "controller")):
            for (c2, bn), (tname, get) in pre_b.items():
                if c2 != cn or bn == "NoCertCfive":
                    continue
                try:
                    b = get(g)
                except KeyError:
                    b = None
                vs = tname.split(" vs ")[1]
                if b is None:
                    rows.append(f"{lab}, {gt} & vs {vs} & not run & -- & {NOT_RUN} & & & \\\\")
                    continue
                hp = holm_p(g, tname, b)
                rows.append(f"{lab}, {gt} & vs {vs} & {'reduced' if b.get('preliminary_reduced') else 'full'} & {b['n_pairs']} & "
                            f"{f(b['mean_diff'], 2, True)} {ci(b)} & ${pv(b['wilcoxon_p'])}$ & "
                            + (f"${pv(hp)}$" if hp is not None else "--") + f" & {f(b['return_diff'], 2, True)}\\\\")
    for arm, lab, tname in (("bme_vs_b", "R4-G: budget $b-\\epsilon$ vs $b$", "bme cost vs b"), ("hand_vs_b", "R4-G: hand margin vs $b$", "hand cost vs b")):
        b = S["R4G"].get(arm)
        hp = HB.get(f"R4G|{tname}", {}).get("p_holm") if b else None
        rows.append(f"{lab} & true cost & full & " + (f"{b['n_pairs']} & {f(b['mean_diff'], 2, True)} {ci(b)} & ${pv(b['wilcoxon_p'])}$ & "
                                                        + (f"${pv(hp)}$" if hp is not None else "--") + f" & {f(b['return_diff'], 2, True)}\\\\"
                                                        if b else f"-- & {NOT_RUN} & & & \\\\"))
    write(T, "tabR4_more.tex", r"""\begin{table}[t]\centering\small
\caption{Round 4 closed-loop conditions C7--C11 and C9L. ``full'': the four midsem agents (or the scripted controller) $\times$
safety seeds 0--2 $\times$ reset seeds 1000--1049 ($n$ = pairs = agent $\times$ reset seed, safety seeds averaged within a pair);
``reduced'': safety seed 0 and reset seeds 1000--1009 only (preliminary). R4-G: three training seeds, evaluation on reset seeds
1000--1049 (pairs = seed $\times$ reset seed). Mean paired cost difference with bootstrap 95\% CI, Wilcoxon $p$, Holm-adjusted $p$
over all Round-4 tests, and return difference. C9 thresholded saturated probabilities and never certified; its rows do not test
learned safe sets (C9L is the corrected threshold, Amendment R4-C).}\label{tab:R4more}
\resizebox{\linewidth}{!}{\begin{tabular}{llrrrrrr}\toprule
condition & comparison & run & $n$ & cost diff [95\% CI] & $p$ & $p$ (Holm) & d return\\\midrule
""" + "\n".join(rows) + "\n\\bottomrule\\end{tabular}}\\end{table}\n")
    # stages whose outputs do not exist yet: the paper still builds and says "not run"
    for n in ("nRFEAlpha", "nRFESelPlain", "nRFERndPlain", "nRFESelSel", "nRFESelPlainRec", "nRFESelSelRec", "nRFEActPlain",
              "nRFEProbes", "nRFECalProbes", "nRFGEps", "nRFGBme", "nRFGEpsN", "nRFDAurocMin", "nRFDAurocMax", "nRFCTau",
              "nRFCFalseSafe", "nRFCTrueSafe", "nRFCRetRate", "nRFICovRand", "nRFICovAgent", "nRFITarget",
              "nRFDSwitchMin", "nRFDSwitchMax", "nRFDEpsMax", "nRFESelMinusRndPos", "nRFESeeds", "nRFGBShareLeB"):
        M.setdefault(n, NOT_RUN)
    for n in ("nRFESelPlainCI", "nRFERndPlainCI", "nRFESelSelCI", "nRFESelPlainRecCI", "nRFESelSelRecCI", "nRFEActPlainCI", "nRFICovRandCI"):
        M.setdefault(n, "")
    body = "% generated by scripts/make_round4_tex.py from results/final/round4/*.json -- do not edit\n" + \
        "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in sorted(M.items()))
    for d in (PAPER, SLIDES):
        with open(os.path.join(d, "numbers_round4.tex"), "w", encoding="utf8") as fh:
            fh.write(body)
    print(f"{len(M)} macros -> paper/numbers_round4.tex, slides/numbers_round4.tex; tables tabR4_*.tex")


def write(d, name, txt):
    with open(os.path.join(d, name), "w", encoding="utf8") as fh:
        fh.write("% generated by scripts/make_round4_tex.py from results/final/round4/*.json -- do not edit\n" + txt)


if __name__ == "__main__":
    main()
