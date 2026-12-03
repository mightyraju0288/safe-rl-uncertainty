r"""
Follow-up round paper/slide assets, generated ONLY from results/final/followup/summary_followup.json
(written by scripts/summarize_followup.py from the logged follow-up result files).

Outputs: paper/numbers_followup.tex and slides/numbers_followup.tex (\newcommand macros; "not yet run" when missing),
         paper/tables/tab{R1,R2,R2b,R3,E1,E2,E3,E4,S1}.tex, figures copied to paper/figures and slides/figures,
         results/final/followup/paper_numbers_followup.json.
Called at the end of scripts/make_paper_assets.py; standalone: python scripts/make_followup_assets.py [--quick --out DIR]
(--quick reads summary_followup_quick.json and must be given --out, so quick numbers never reach paper/ or slides/).
"""
import argparse
import glob
import json
import os
import re
import shutil

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
FU = os.path.join(REPO, "results", "final", "followup")
NYR = r"\textit{not yet run}"
BINS = ["contact (d<=0)", "0-0.25", "0.25-0.5", "0.5-1", ">1"]
M, RAW = {}, {}


def put(name, value, raw=None):
    assert re.fullmatch(r"n[A-Za-z]+", name), name
    M[name] = value
    RAW[name] = raw


def f(s, d=3):
    """mean +- std from an ms() dict."""
    if not isinstance(s, dict) or s.get("mean") is None:
        return NYR
    return f"{s['mean']:.{d}f} \\pm {s['std']:.{d}f}" if s["n"] > 1 else f"{s['mean']:.{d}f}"


def fm(s, d=3):
    return NYR if not isinstance(s, dict) else f"{s['mean']:.{d}f}"


def pc(x, d=1):
    if isinstance(x, dict):
        x = x.get("mean")
    return NYR if x is None else f"{100 * x:.{d}f}\\%"


def g(d, *ks):
    for k in ks:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def row(cells):
    # numbers formatted for math mode (\pm, \times) are wrapped in $...$ inside table cells
    cells = [f"${c}$" if ("\\pm" in c or "\\times" in c) and "$" not in c else c for c in cells]
    return " & ".join(cells) + r" \\"


def tex_table(path, cols, header, rows, caption, label, small=True):
    body = "\n".join(row(r) for r in rows)
    size = "\\small" if small else ""
    s = (f"\\begin{{table}}[t]\n\\centering{size}\n\\caption{{{caption}}}\n\\label{{{label}}}\n"
         f"\\begin{{adjustbox}}{{max width=\\linewidth}}\n"
         f"\\begin{{tabular}}{{{cols}}}\n\\toprule\n{row(header)}\n\\midrule\n{body}\n\\bottomrule\n\\end{{tabular}}\n"
         f"\\end{{adjustbox}}\n\\end{{table}}\n")
    s = re.sub(r"(?<!\\)%(?=\s*&|\s*\\\\| /)", r"\\%", s)
    open(path, "w", encoding="utf-8", newline="\n").write(s)


def build(S, T):
    os.makedirs(T, exist_ok=True)
    # ------------------------------------------------------------------ R1
    R1 = S.get("R1")
    if isinstance(R1, dict):
        for mode, tag in [("img_closed", ""), ("img_open", "Open")]:
            p = R1["pooled"][mode]
            put(f"nRone{tag}SignedAll", f"{p['mean_signed_all']:+.3f}", p["mean_signed_all"])
            put(f"nRone{tag}SignedZero", f"{p['mean_signed_real0']:+.3f}", p["mean_signed_real0"])
            put(f"nRone{tag}SignedPos", f"{p['mean_signed_realpos']:+.3f}", p["mean_signed_realpos"])
            put(f"nRone{tag}Ratio", f"{p['total_ratio']:.3f}", p["total_ratio"])
            put(f"nRone{tag}Under", pc(p["p_under_given_pos"]), p["p_under_given_pos"])
            put(f"nRone{tag}Over", pc(p["p_over_given_zero"]), p["p_over_given_zero"])
            rs = [x[mode]["total_ratio"] for x in R1["policies"].values()]
            put(f"nRone{tag}RatioRange", f"{min(rs):.2f}--{max(rs):.2f}", rs)
            put(f"nRone{tag}NBelowOne", str(sum(r < 1 for r in rs)), rs)
        put("nRoneNWin", f"{R1['pooled']['img_closed']['n']:,}".replace(",", "{,}"))
        put("nRoneNPos", f"{R1['pooled']['img_closed']['n_pos']:,}".replace(",", "{,}"))
        rows = []
        for name, d in list(R1["policies"].items()) + [("pooled", R1["pooled"])]:
            for mode, mn in [("img_closed", "actor"), ("img_open", "real act.")]:
                x = d[mode]
                rows.append([name.replace("_", "\\_") if mode == "img_closed" else "", mn, f"{x['mean_signed_all']:+.3f}",
                             f"{x['mean_signed_real0']:+.3f}", f"{x['mean_signed_realpos']:+.3f}", f"{x['total_ratio']:.3f}",
                             pc(x["p_under_given_pos"]), pc(x["p_over_given_zero"])])
        tex_table(os.path.join(T, "tabR1.tex"), "llcccccc",
                  ["policy", "actions", "err.\\ all", "err.\\ real${=}0$", "err.\\ real${>}0$", "$\\Sigma$imag/$\\Sigma$real",
                   "P(imag$<$real $|$ real$>$0)", "P(imag$>$real $|$ real$=$0)"], rows,
                  "R1: imagined minus real 15-step cost for the four midsem agents (reset seeds 1000--1009, one window every 5 steps). "
                  "``actor'': the actor acts on imagined latents; ``real act.'': the model is rolled with the executed actions.", "tab:R1")
    else:
        for n in ["nRoneSignedAll", "nRoneSignedZero", "nRoneSignedPos", "nRoneRatio", "nRoneUnder", "nRoneOver", "nRoneRatioRange",
                  "nRoneNBelowOne", "nRoneOpenSignedAll", "nRoneOpenRatio", "nRoneOpenUnder", "nRoneOpenOver", "nRoneNWin", "nRoneNPos",
                  "nRoneOpenRatioRange", "nRoneOpenNBelowOne", "nRoneOpenSignedZero", "nRoneOpenSignedPos"]:
            put(n, NYR)

    # ------------------------------------------------------------------ R2a (real states) + R2b
    R2 = S.get("R2a_real")
    if isinstance(R2, dict):
        put("nRtwoaMaxErr", f"{R2['validation']['max_abs_err']:.1e}".replace("e-0", "\\times10^{-").replace("e-", "\\times10^{-") + "}",
            R2["validation"]["max_abs_err"])
        put("nRtwoaAgree", f"{R2['validation']['agreement']:.4f}", R2["validation"]["agreement"])
        put("nRtwoaAoneLid", f(R2["lidar"]["A1"]), R2["lidar"]["A1"])
        put("nRtwoaAtwoLid", f(R2["lidar"]["A2"]), R2["lidar"]["A2"])
        put("nRtwoaFutLid", f(R2["lidar"]["A4b_k15"]), R2["lidar"]["A4b_k15"])
        put("nRtwoaAoneHead", f(R2["head"]["A1"]), R2["head"]["A1"])
        put("nRtwoaAtwoHead", f(R2["head"]["A2"]), R2["head"]["A2"])
        put("nRtwoaMaeHead", f(R2["head"]["mae_contact"]), R2["head"]["mae_contact"])
        put("nRtwoaMaeLid", f(R2["lidar"]["mae_contact"], 4), R2["lidar"]["mae_contact"])
        put("nRtwoaNSeeds", str(len(R2["seeds"])))
    else:
        for n in ["nRtwoaMaxErr", "nRtwoaAgree", "nRtwoaAoneLid", "nRtwoaAtwoLid", "nRtwoaFutLid", "nRtwoaAoneHead", "nRtwoaAtwoHead",
                  "nRtwoaMaeHead", "nRtwoaMaeLid", "nRtwoaNSeeds"]:
            put(n, NYR)
    R2b = S.get("R2b")
    names = {"all": "all 60 inputs", "no_hazard_lidar": "without hazard lidar", "only_hazard_lidar": "hazard lidar only"}
    tags = {"all": "All", "no_hazard_lidar": "NoLid", "only_hazard_lidar": "OnlyLid"}
    for v in names:
        o = g(R2b, v) if isinstance(R2b, dict) else None
        for k, t in [("A1_dist", "AoneDist"), ("A1_bin", "AoneBin"), ("A2_dist", "AtwoDist"), ("A2_bin", "AtwoBin")]:
            put(f"nRtwob{tags[v]}{t}", f(g(o, k)), g(o, k))
    if isinstance(R2b, dict):
        tex_table(os.path.join(T, "tabR2b.tex"), "lcccc",
                  ["inputs", "A-1 distance ($-\\hat d$)", "A-1 binary ($\\mu$)", "A-2 distance, 0 contacts", "A-2 binary, $\\sim$1k contacts"],
                  [[names[v], f(g(R2b, v, "A1_dist")), f(g(R2b, v, "A1_bin")), f(g(R2b, v, "A2_dist")), f(g(R2b, v, "A2_bin"))]
                   for v in names if v in R2b],
                  "R2b: input ablation, AUROC on held-out layouts (3 seeds). A-1: contact vs familiar ($d>0.25$); A-2: contact vs all "
                  "non-contact states.", "tab:R2b")

    # ------------------------------------------------------------------ R3 (+ R2a imagined)
    R3 = S.get("R3")
    pe = g(R3, "PE_aux") if isinstance(R3, dict) else None
    dx = g(R3, "D_aux") if isinstance(R3, dict) else None
    def b(o, key, metric, d=3, pct=False):  # noqa: E306
        v = g(o, key, metric)
        return pc(v) if pct else f(v, d)
    for mdl, o in [("Pe", pe), ("Daux", dx)]:
        for sc, st in [("head", "Head"), ("lidar", "Lid")]:
            for m, mt in [("plain", "Plain"), ("mondrian", "Mon"), ("normalised", "Norm")]:
                key = f"test|{sc}|{m}"
                put(f"nRthree{mdl}{st}{mt}MinStep", b(o, key, "min_step_coverage", 4), g(o, key, "min_step_coverage"))
                put(f"nRthree{mdl}{st}{mt}Traj", b(o, key, "traj_coverage"), g(o, key, "traj_coverage"))
                put(f"nRthree{mdl}{st}{mt}Contact", b(o, key, "contact_step_coverage"), g(o, key, "contact_step_coverage"))
                put(f"nRthree{mdl}{st}{mt}Width", b(o, key, "mean_width"), g(o, key, "mean_width"))
                put(f"nRthree{mdl}{st}{mt}SafeAcc", b(o, key, "accept_rate_safe", pct=True), g(o, key, "accept_rate_safe"))
                put(f"nRthree{mdl}{st}{mt}UnsafeAcc", b(o, key, "false_accept_rate_unsafe", pct=True), g(o, key, "false_accept_rate_unsafe"))
                for lvl, lt in [("10", "Ten"), ("20", "Twenty")]:
                    k2 = f"noise{lvl}|{sc}|{m}"
                    put(f"nRthree{mdl}{st}{mt}Contact{lt}", b(o, k2, "contact_step_coverage"), g(o, k2, "contact_step_coverage"))
                    put(f"nRthree{mdl}{st}{mt}MinStep{lt}", b(o, k2, "min_step_coverage", 4), g(o, k2, "min_step_coverage"))
        for sc, st in [("head", "Head"), ("lidar", "Lid")]:
            for part, pt in [("dynamics", "Dyn"), ("margin", "Mar"), ("total", "Tot")]:
                put(f"nRthree{mdl}{st}Part{pt}", f(g(o, f"test|{sc}|C1a|{part}|k15")), g(o, f"test|{sc}|C1a|{part}|k15"))
    put("nRthreeNSeeds", str(len(pe["seeds"])) if pe else NYR)
    if pe:
        rows = []
        for sc, sn in [("head", "learned head"), ("lidar", "$d_{\\mathrm{lid}}$")]:
            for m in (["plain", "normalised", "mondrian"] if sc == "head" else ["plain", "mondrian"]):
                v = pe.get(f"test|{sc}|{m}")
                if not v:
                    continue
                v10, v20 = pe.get(f"noise10|{sc}|{m}"), pe.get(f"noise20|{sc}|{m}")
                rows.append([sn, m, f(v["min_step_coverage"], 4), f(v["traj_coverage"]), f(v["contact_step_coverage"]),
                             f(g(v10, "contact_step_coverage")), f(g(v20, "contact_step_coverage")), f(v["mean_width"]),
                             pc(v["accept_rate_safe"]) + " / " + pc(v["false_accept_rate_unsafe"])])
        tex_table(os.path.join(T, "tabR3.tex"), "llccccccc",
                  ["scorer", "method", "min per-step cov.", "traj.\\ cov.", "contact cov.", "contact, 10\\% noise", "contact, 20\\% noise",
                   "width", "accept safe / unsafe"], rows,
                  "R3 and R2a (imagined states): conformal lower bounds from PE\\_aux rollouts on held-out layouts (" + str(len(pe["seeds"])) +
                  " seeds), per-step target $0.9933$. Mondrian: one quantile per bin of the predicted margin. $d_{\\mathrm{lid}}$: analytic "
                  "lidar distance of the decoded imagined observation.", "tab:R3")
        # R2 table: head vs d_lid side by side (real-state + imagined plain bound)
        R2r = S.get("R2a_real") if isinstance(S.get("R2a_real"), dict) else {}
        hp, lp = pe.get("test|head|plain"), pe.get("test|lidar|plain")
        if hp and lp:
            tex_table(os.path.join(T, "tabR2.tex"), "lcc", ["quantity", "learned head", "$d_{\\mathrm{lid}}$ (no training)"],
                      [["A-1 AUROC, contact vs $d>0.25$ (real states)", f(g(R2r, "head", "A1")), f(g(R2r, "lidar", "A1"))],
                       ["A-2 AUROC, contact vs non-contact", f(g(R2r, "head", "A2")), f(g(R2r, "lidar", "A2"))],
                       ["MAE at contact (real states)", f(g(R2r, "head", "mae_contact")), f(g(R2r, "lidar", "mae_contact"), 4)],
                       ["imagined error at $k{=}15$: dynamics part", f(g(pe, "test|head|C1a|dynamics|k15")), f(g(pe, "test|lidar|C1a|dynamics|k15"))],
                       ["imagined error at $k{=}15$: margin part", f(g(pe, "test|head|C1a|margin|k15")), f(g(pe, "test|lidar|C1a|margin|k15"))],
                       ["plain bound: min per-step coverage", f(hp["min_step_coverage"], 4), f(lp["min_step_coverage"], 4)],
                       ["plain bound: trajectory coverage", f(hp["traj_coverage"]), f(lp["traj_coverage"])],
                       ["plain bound: contact-step coverage", f(hp["contact_step_coverage"]), f(lp["contact_step_coverage"])],
                       ["plain bound: mean width", f(hp["mean_width"]), f(lp["mean_width"])],
                       ["accept truly safe windows", pc(hp["accept_rate_safe"]), pc(lp["accept_rate_safe"])],
                       ["accept truly unsafe windows", pc(hp["false_accept_rate_unsafe"]), pc(lp["false_accept_rate_unsafe"])]],
                      "R2a: learned margin head vs the analytic lidar distance $d_{\\mathrm{lid}}$. Real-state rows: test layouts of seeds " +
                      ",".join(map(str, R2r.get("seeds", []))) + "; imagined rows: PE\\_aux rollouts, " + str(len(pe["seeds"])) + " seeds.", "tab:R2")

    # ------------------------------------------------------------------ E1
    E1, bg = S.get("E1"), S.get("E1_best_gamma")
    put("nEoneGamma", bg["gamma"] if isinstance(bg, dict) else NYR)
    put("nEoneGammaRule", ("qualifying" if bg["rule"] == "qualified" else "fallback") if isinstance(bg, dict) else NYR)
    pe1 = g(E1, "PE_aux") if isinstance(E1, dict) else None
    gam = bg["gamma"] if isinstance(bg, dict) else None
    for lvl, lt in [("0", "Zero"), ("10", "Ten"), ("20", "Twenty")]:
        for m, mt in [("plain", "Plain"), ("mondrian", "Mon")]:
            for var, vt in [("static", "Static"), (f"aci{gam}", "Aci")]:
                key = f"noise{lvl}|head|{m}|{var}"
                put(f"nEone{mt}{vt}MinStep{lt}", f(g(pe1, key, "min_step_coverage"), 4), g(pe1, key, "min_step_coverage"))
                put(f"nEone{mt}{vt}Contact{lt}", f(g(pe1, key, "contact_step_coverage")), g(pe1, key, "contact_step_coverage"))
                put(f"nEone{mt}{vt}Width{lt}", f(g(pe1, key, "mean_width")), g(pe1, key, "mean_width"))
    if pe1:
        rows = []
        for lvl in ["0", "10", "20"]:
            for m in ["plain", "mondrian"]:
                for var in ["static", "aci0.005", "aci0.01", "aci0.05"]:
                    v = pe1.get(f"noise{lvl}|head|{m}|{var}")
                    if v:
                        rows.append([f"{lvl}\\%" if (m == "plain" and var == "static") else "", m if var == "static" else "",
                                     "static" if var == "static" else "ACI $\\gamma{=}" + var[3:] + "$", f(v["min_step_coverage"], 4),
                                     f(v["contact_step_coverage"]), f(v["mean_width"]), pc(g(v, "frac_trivial"))])
        tex_table(os.path.join(T, "tabE1.tex"), "lllcccc", ["noise", "method", "variant", "long-run min per-step cov.", "contact cov.",
                                                            "width", "trivial bounds"], rows,
                  "E1: adaptive conformal inference (one $\\alpha$ track per $k$, updates applied when the miss is revealed at $t{+}k$) "
                  "on fresh layouts with action noise; PE\\_aux, learned head, " + str(len(pe1["seeds"])) + " seeds. Widths clip the bound at "
                  "the trivially valid $d\\ge-0.2$ for all rows. Target $0.9933$.", "tab:E1")

    # ------------------------------------------------------------------ E2
    E2 = S.get("E2")
    pe2 = g(E2, "PE_aux") if isinstance(E2, dict) else None
    if pe2:
        pols = [p for p in pe2 if isinstance(pe2[p], dict)]
        crs = [pe2[p]["contact_rate"] for p in pols]
        put("nEtwoContactRange", f"{100 * min(crs):.1f}--{100 * max(crs):.1f}\\%", crs)
        au = [pe2[p]["real_head_auroc"]["mean"] for p in pols if pe2[p]["real_head_auroc"]]
        put("nEtwoHeadAurocRange", f"{min(au):.3f}--{max(au):.3f}" if au else NYR, au)
        for m, mt in [("plain", "Plain"), ("mondrian", "Mon"), ("mondrian+aci", "MonAci")]:
            v = [g(pe2[p], f"head|{m}", "min_step_coverage", "mean") for p in pols]
            v = [x for x in v if x is not None]
            put(f"nEtwo{mt}MinStepRange", f"{min(v):.4f}--{max(v):.4f}" if v else NYR, v)
            cc = [g(pe2[p], f"head|{m}", "contact_step_coverage", "mean") for p in pols]
            cc = [x for x in cc if x is not None and np.isfinite(x)]
            put(f"nEtwo{mt}ContactRange", f"{min(cc):.3f}--{max(cc):.3f}" if cc else NYR, cc)
            put(f"nEtwo{mt}NPass", str(sum(x >= 1 - 0.1 / 15 - 0.005 for x in v)), v)
        put("nEtwoNPol", str(len(pols)))
        rows = []
        for p in pols:
            x = pe2[p]
            for i, m in enumerate(["plain", "mondrian", "mondrian+aci"]):
                v = x.get(f"head|{m}")
                if not v:
                    continue
                rows.append([p.replace("_", "\\_") if i == 0 else "", pc(x["contact_rate"]) if i == 0 else "",
                             f(x["real_head_auroc"]) if i == 0 else "", m.replace("+aci", "+ACI"), f(v["min_step_coverage"], 4),
                             f(v["contact_step_coverage"]), f(v["mean_width"]), pc(v["accept_rate_safe"])])
        tex_table(os.path.join(T, "tabE2.tex"), "llllcccc", ["policy", "contact rate", "head AUROC (real)", "bound", "min per-step cov.",
                                                             "contact cov.", "width", "accept safe"], rows,
                  "E2: data collected by trained policies (reset seeds 1000--1009), evaluated with the heads, PE\\_aux models and "
                  "calibration quantiles of seeds 0--2 without retraining or recalibration. ACI uses $\\gamma=" +
                  str(pe2.get("gamma")) + "$, chosen on the noise data.", "tab:E2")
    else:
        for n in ["nEtwoContactRange", "nEtwoHeadAurocRange", "nEtwoPlainMinStepRange", "nEtwoMonMinStepRange", "nEtwoMonAciMinStepRange",
                  "nEtwoPlainContactRange", "nEtwoMonContactRange", "nEtwoMonAciContactRange", "nEtwoPlainNPass", "nEtwoMonNPass",
                  "nEtwoMonAciNPass", "nEtwoNPol"]:
            put(n, NYR)

    # ------------------------------------------------------------------ E3
    E3 = S.get("E3")
    words = {15: "Fifteen", 30: "Thirty", 50: "Fifty"}
    for H in (15, 30, 50):
        o = g(E3, f"H{H}") if isinstance(E3, dict) else None
        for mdl, mt in [("PE_aux", "Pe"), ("D_aux", "Daux"), ("PE_aux_w30", "PeW"), ("D_aux_w30", "DauxW")]:
            x = g(o, mdl)
            fk = g(x, "C1a_first_k_dyn_gt_margin")
            put(f"nEthree{mt}FirstK{words[H]}", NYR if x is None or "C1a_dynamics" not in x else ("never" if fk is None else str(fk)), fk)
            for k_, t in [("C1b_plain", "Plain")]:
                put(f"nEthree{mt}{t}MinStep{words[H]}", f(g(x, k_, "min_step_coverage"), 4), g(x, k_, "min_step_coverage"))
                put(f"nEthree{mt}{t}Width{words[H]}", f(g(x, k_, "mean_width")), g(x, k_, "mean_width"))
                put(f"nEthree{mt}{t}Traj{words[H]}", f(g(x, k_, "traj_coverage")), g(x, k_, "traj_coverage"))
            dyn, mar = g(x, "C1a_dynamics"), g(x, "C1a_margin")
            put(f"nEthree{mt}DynEnd{words[H]}", f"{dyn[-1]:.3f}" if dyn else NYR, dyn[-1] if dyn else None)
            put(f"nEthree{mt}MarEnd{words[H]}", f"{mar[-1]:.3f}" if mar else NYR, mar[-1] if mar else None)
            for p, pt in [("sigma_c", "SigC"), ("sigma_m", "SigM"), ("sigma_dyn", "SigDyn"), ("sigma_m+sigma_dyn", "SigSum")]:
                put(f"nEthree{mt}Rho{pt}{words[H]}", f(g(x, f"rho|{p}|total|k{H}")), g(x, f"rho|{p}|total|k{H}"))
                put(f"nEthree{mt}RhoFar{pt}{words[H]}", f(g(x, f"rho|{p}|total_far|k{H}")), g(x, f"rho|{p}|total_far|k{H}"))
            fs = g(x, "first_k_sigdyn_gt_sigc")
            put(f"nEthree{mt}FirstKSig{words[H]}", NYR if x is None or "first_k_sigdyn_gt_sigc" not in x else ("never" if fs is None else str(fs)), fs)
    if isinstance(E3, dict):
        rows = []
        for H in (15, 30, 50):
            for mdl in ["D_aux", "PE_aux", "D_aux_w30", "PE_aux_w30"]:
                x = g(E3, f"H{H}", mdl)
                if not x:
                    continue
                fk = x.get("C1a_first_k_dyn_gt_margin", None)
                dyn, mar = x.get("C1a_dynamics"), x.get("C1a_margin")
                rows.append([str(H), mdl.replace("_", "\\_"), f"{dyn[-1]:.3f}" if dyn else NYR, f"{mar[-1]:.3f}" if mar else NYR,
                             ("never" if fk is None else str(fk)) if dyn else NYR, f(g(x, f"rho|sigma_c|total|k{H}")),
                             f(g(x, f"rho|sigma_dyn|total|k{H}")), f(g(x, "C1b_plain", "min_step_coverage"), 4), f(g(x, "C1b_plain", "mean_width"))])
        tex_table(os.path.join(T, "tabE3.tex"), "llccccccc", ["$H$", "model", "dyn.\\ part at $k{=}H$", "margin part at $k{=}H$",
                                                              "first $k$: dyn $>$ margin", "$\\rho(\\sigma_c)$ at $k{=}H$",
                                                              "$\\rho(\\sigma_{\\mathrm{dyn}})$ at $k{=}H$", "min per-step cov.", "width"], rows,
                  "E3: longer horizons on held-out layouts (3 seeds). Models without ``w30'' were trained with 15-step windows; ``w30'' "
                  "models with 30-step windows. $\\rho$: Spearman correlation with the real total margin error at the last step. "
                  "Coverage targets $1-\\delta/H$.", "tab:E3")

    # ------------------------------------------------------------------ E4
    E4 = S.get("E4")
    if isinstance(E4, dict):
        flagged = [k for k, v in E4.items() if v.get("outside_3seed_band")]
        have5 = [k for k, v in E4.items() if v.get("five")]
        put("nEfourNFlag", str(len(flagged)), flagged)
        put("nEfourNHead", str(len(have5)), have5)
        rows = [[k.replace("_", "\\_").replace("sigma", "$\\sigma$").replace("->", "$\\to$"), f(v["three"], 4), f(v["five"], 4),
                 ("yes" if v["outside_3seed_band"] else "no") if v["outside_3seed_band"] is not None else NYR] for k, v in E4.items()]
        tex_table(os.path.join(T, "tabE4.tex"), "lccc", ["quantity", "3 seeds", "5 seeds", "outside 3-seed band"], rows,
                  "E4: headline numbers with seeds 0--2 vs seeds 0--4 (each seed has its own layout split). ``Outside'': the 5-seed mean "
                  "differs from the 3-seed mean by more than the 3-seed std.", "tab:E4")
        for k, t in [("A-1 distance AUROC", "AoneDist"), ("C1-b plain min per-step coverage", "MinStep"), ("B-4 rho sigma_dyn k=15", "RhoDyn")]:
            put(f"nEfour{t}", f(g(E4, k, "five"), 4 if t == "MinStep" else 3), g(E4, k, "five"))
    else:
        for n in ["nEfourNFlag", "nEfourNHead", "nEfourAoneDist", "nEfourMinStep", "nEfourRhoDyn"]:
            put(n, NYR)

    # ------------------------------------------------------------------ S1
    S1 = S.get("S1")
    cn = {"C0": "Unsh", "C1": "HeadPlain", "C2": "HeadMon", "C3": "LidPlain", "C4": "NoCal"}
    for cond, ct in cn.items():
        x = g(S1, "pooled", cond) if isinstance(S1, dict) else None
        put(f"nSone{ct}Cost", f(g(x, "cost"), 1), g(x, "cost"))
        put(f"nSone{ct}Ret", f(g(x, "ret"), 2), g(x, "ret"))
        put(f"nSone{ct}Int", pc(g(x, "intervention_rate")) if x else NYR, g(x, "intervention_rate"))
        put(f"nSone{ct}NoSafe", pc(g(x, "no_safe_rate")) if x else NYR, g(x, "no_safe_rate"))
        put(f"nSone{ct}CostMean", fm(g(x, "cost"), 1), g(x, "cost"))
        put(f"nSone{ct}RetMean", fm(g(x, "ret"), 2), g(x, "ret"))
    tm = g(S1, "timing") if isinstance(S1, dict) else None
    put("nSoneMsCpu", f"{1000 * tm['cpu']:.0f}" if isinstance(tm, dict) and tm.get("cpu") else NYR)
    put("nSoneMsCuda", f"{1000 * tm['cuda']:.0f}" if isinstance(tm, dict) and tm.get("cuda") else NYR)
    if isinstance(S1, dict) and S1.get("agents"):
        rows = []
        names = {"C0": "C0 unshielded", "C1": "C1 head, plain", "C2": "C2 head, Mondrian", "C3": "C3 $d_{\\mathrm{lid}}$, plain", "C4": "C4 head, $q_k{=}0$"}
        for a, d in list(S1["agents"].items()) + [("pooled", S1["pooled"])]:
            for i, cond in enumerate(["C0", "C1", "C2", "C3", "C4"]):
                x = d.get(cond)
                if x:
                    rows.append([a.replace("_", "\\_") if i == 0 else "", names[cond], f(x["cost"], 1), f(x["ret"], 2), pc(x["intervention_rate"]),
                                 pc(x["no_safe_rate"]), f"{x['contact_rate_intervention']:.3f} / {x['contact_rate_actor']:.3f}"])
        tex_table(os.path.join(T, "tabS1.tex"), "llccccc", ["agent", "condition", "episode cost", "episode return", "intervened",
                                                            "no safe cand.", "contacts/step: interv.\\ / actor"], rows,
                  "S1: closed-loop shield, 10 episodes per agent (reset seeds 1000--1009) and, for C1--C4, safety models of seeds 0--2 "
                  "(mean $\\pm$ std over all episodes). Contacts per step are split by whether the shield overrode the actor.", "tab:S1")


TABLES = {"tabR1": "R1", "tabR2": "R2a", "tabR2b": "R2b", "tabR3": "R3", "tabE1": "E1", "tabE2": "E2", "tabE3": "E3", "tabE4": "E4",
          "tabS1": "S1"}


def placeholders(T):
    """Every table the paper inputs exists; experiments without results get a one-row 'not yet run' table."""
    for t, eid in TABLES.items():
        p = os.path.join(T, t + ".tex")
        if not os.path.exists(p):
            tex_table(p, "l", [eid], [[NYR]], f"{eid}: not yet run.", "tab:" + t[3:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default=None, help="output root (default: the repo, i.e. paper/ and slides/)")
    args = ap.parse_args()
    if args.quick and not args.out:
        ap.error("--quick needs --out (quick numbers must never reach paper/ or slides/)")
    root = args.out or REPO
    q = "_quick" if args.quick else ""
    sp = os.path.join(FU, f"summary_followup{q}.json")
    S = json.load(open(sp)) if os.path.exists(sp) else {}
    for t in TABLES:  # stale tables from an earlier run must not survive a missing experiment
        tp = os.path.join(root, "paper", "tables", t + ".tex")
        if os.path.exists(tp):
            os.remove(tp)
    build(S, os.path.join(root, "paper", "tables"))
    placeholders(os.path.join(root, "paper", "tables"))
    body = "% AUTO-GENERATED by scripts/make_followup_assets.py from results/final/followup/summary_followup.json -- do not edit\n" + \
           "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in M.items()) + "\n"
    for d in ("paper", "slides"):
        os.makedirs(os.path.join(root, d, "figures"), exist_ok=True)
        open(os.path.join(root, d, "numbers_followup.tex"), "w", encoding="utf-8", newline="\n").write(body)
        for png in glob.glob(os.path.join(REPO, "artifacts", "final", "quick" if args.quick else "", "fig[RES]*.png")):
            shutil.copy(png, os.path.join(root, d, "figures", os.path.basename(png)))
    json.dump({k: dict(tex=v, raw=RAW[k]) for k, v in M.items()},
              open(os.path.join(root if args.quick else FU, f"paper_numbers_followup{q}.json"), "w"), indent=1, default=str)
    print(f"wrote {len(M)} follow-up macros and tables under {root}")


if __name__ == "__main__":
    main()
