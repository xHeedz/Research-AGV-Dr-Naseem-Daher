"""
Short paper draft (IEEE conference format, two columns) of the work so far, written once and output as
LaTeX (for Overleaf, IEEEtran class) and as a PDF preview (HTML with MathJax printed by Chrome).

    python scripts/paper_draft.py
writes ../15-11-2026/paper_draft.tex and ../15-11-2026/paper_draft_preview.pdf
"""
import html
import os
import re
import subprocess
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from paths import DATA_DIR  # noqa: E402

OUT_DIR = os.path.abspath(os.path.join(DATA_DIR, "..", "..", "15-11-2026"))

TITLE = "A Transferable Driver Aggressiveness Index: Closed-Form Scoring, Learned Term Shapes and a Reward-Conditioned Labeling Agent"
AUTHORS = [("Hadi Al Shmaissani", "Department of Electrical and Computer Engineering, American University of Beirut, Lebanon"),
           ("Naseem Daher", "Department of Electrical and Computer Engineering, American University of Beirut, Lebanon")]
ABSTRACT = (
    "Driver aggressiveness scores are usually tuned on one data set and lose their meaning on roads with other speeds, "
    "densities and rules. This paper presents an aggressiveness index built from four kinematic terms (speed, "
    "acceleration, closeness to the leading vehicle and lateral offset), extended with physically motivated signals "
    "(time to collision, speed relative to the limit and to the surrounding traffic, and the residual against the "
    "Intelligent Driver Model). The shape of each term is chosen with a Kolmogorov-Arnold network, the weights are "
    "selected as a multi-objective problem between real and simulated drivers, and a reinforcement learning agent "
    "labels drivers online under a risk-weighted reward whose parameters are inputs of the policy, so they can be tuned "
    "without retraining. On the UAH-DriveSet, combining the continuous terms with the threshold cues of the DriveSafe "
    "application and a five-minute memory reaches an AUC of 0.951 on one-minute windows, above DriveSafe itself (0.942). "
    "Fitted on American freeway data and tested on German highways (highD), the index keeps an AUC of 0.93, within 0.01 "
    "of a model fitted in Germany, provided the training data covers free-flow speeds.")
KEYWORDS = "driver behavior, aggressiveness index, reinforcement learning, Kolmogorov-Arnold networks, domain transfer"

# blocks: ("h", title) section, ("hh", title) subsection, ("p", text with $math$), ("eq", latex), ("table", caption, rows)
BODY = [
    ("h", "Introduction"),
    ("p", "Aggressive driving (short headways, hard acceleration and braking, speeding and abrupt lane changes) is a "
          "major factor in road crashes, and scoring it is needed both for driver monitoring and for populating traffic "
          "simulators with realistic agents. Labelled data are scarce: the UAH-DriveSet [1] provides trips labelled "
          "normal, drowsy or aggressive and scored by the DriveSafe smartphone application, while large trajectory sets "
          "such as NGSIM [3] in the United States and highD [2] and exiD [8] in Germany carry no behavior labels. A "
          "useful index must therefore be learned where labels exist and transfer to roads where they do not."),
    ("p", "The contributions are: (i) a closed-form index whose term shapes are selected from the curves learned by a "
          "Kolmogorov-Arnold network (KAN) [5]; (ii) a comparison with the DriveSafe scores recorded with UAH and a combined "
          "formulation that outperforms both; (iii) a labeling agent trained with proximal policy optimization (PPO) [6] "
          "whose reward parameters are policy inputs, in the spirit of dynamic-weight multi-objective RL [9]; and (iv) a "
          "transfer test from American to German roads."),
    ("h", "Related Work"),
    ("p", "DriveSafe [1] scores trips from smartphone sensors by counting threshold events (harsh acceleration, braking "
          "and turning) per kilometre and by measuring overspeeding, close following, weaving and drifting, then combines "
          "seven sub-scores into normal, drowsy and aggressive ratios. Car-following models such as the Intelligent "
          "Driver Model [4] describe how a calm driver accelerates given speed and gap, and their residual is a natural "
          "measure of departure from calm driving. Trajectory data sets from drones [2], [8] and video [3] give large, "
          "unlabelled populations on different road types and countries. Kolmogorov-Arnold networks [5] place learnable "
          "univariate functions on edges and can be read back as closed-form expressions. Multi-objective reinforcement "
          "learning with dynamic weights [9] trains one policy conditioned on the preference weights, which is the idea "
          "used here to expose reward parameters as tuning knobs."),
    ("h", "Aggressiveness Index"),
    ("hh", "Terms"),
    ("p", "For a vehicle with speed $v$ (km/h), acceleration $a$ (m/s$^2$), gap $s$ (m) and time headway $\\tau = s/v$ to "
          "its leader, and lateral offset $y$ from the lane centre (m), the normalized terms are"),
    ("eq", "\\hat v = \\min\\left(\\tfrac{v}{150},1\\right),\\quad \\hat a = \\min\\left(\\tfrac{|a|}{5},1\\right),"),
    ("eq", "\\hat \\ell = \\min\\left(\\tfrac{|y|}{1.5},1\\right),"),
    ("eq", "\\hat g = \\alpha\\left(1-\\tfrac{s}{50}\\right)^2 + (1-\\alpha)\\left(1-\\tfrac{\\tau}{3}\\right)^2"),
    ("p", "for $0 < s \\le 50$ m and $0 < \\tau \\le 3$ s,"),
    ("p", "with $\\hat g = 0$ when no leader is present and $\\alpha$ mixing distance and time closeness. The index over a "
          "window is the weighted mean of the known terms $\\mathcal{K}$ (unknown inputs are left out rather than set to "
          "zero):"),
    ("eq", "\\mathrm{AI} = 100\\,\\frac{\\sum_{k\\in\\mathcal{K}} w_k\\, \\bar x_k}{\\sum_{k\\in\\mathcal{K}} w_k}, \\qquad "
           "\\bar x_k = \\frac{1}{|W|}\\sum_{t\\in W} x_k(t)."),
    ("p", "Leaving unknown terms out is equivalent to imputing each one with the weighted mean of the known terms: "
          "writing $S = \\sum_{k\\in\\mathcal{K}} w_k \\bar x_k / \\sum_{k\\in\\mathcal{K}} w_k$ and setting "
          "$\\bar x_j = S$ for every unknown $j$ gives $\\sum_k w_k \\bar x_k / \\sum_k w_k = S$, so a missing sensor neither "
          "raises nor lowers the score, whereas imputing zero would bias it toward calm."),
    ("hh", "Physically motivated signals"),
    ("p", "Four signals extend the state: time to collision $\\mathrm{TTC} = s/\\Delta v$ with term "
          "$(1-\\mathrm{TTC}/4)^2$, speed relative to the limit $(v-v_{\\lim})/v_{\\lim}$, speed relative to the traffic "
          "around $(v-\\bar v)/\\max(\\bar v,10)$, which captures going with the flow when no limit applies, and the "
          "residual $a - a^\\ast$ against the Intelligent Driver Model [4]:"),
    ("eq", "a^\\ast = a_{\\max}\\left[1-\\left(\\tfrac{v}{v_0}\\right)^4-\\left(\\tfrac{s^\\ast}{s}\\right)^2\\right],"),
    ("eq", "s^\\ast = s_0 + vT + \\frac{v\\,\\Delta v}{2\\sqrt{a_{\\max} b}}."),
    ("hh", "Learned term shapes"),
    ("p", "A KAN models $P(\\mathrm{aggressive}) = \\sigma\\left(b + \\sum_i \\phi_i(x_i)\\right)$ with one learned function "
          "per input, $\\phi_i(x) = w_i\\,\\mathrm{silu}(x) + \\sum_j c_{ij} B_j(x)$, where $B_j$ are cubic B-splines on a "
          "grid of five intervals, trained by minimizing the cross-entropy. Each learned $\\phi_i$ is then fitted with "
          "$a f(x) + c$, $f \\in \\{x, x^2, x^3, \\sqrt{x}, |x|, e^x\\}$, and the simplest shape within 0.01 of the best "
          "$R^2$ is kept. On real drivers speed is cubic ($R^2$ 0.99), acceleration linear (1.00) and closeness quadratic "
          "(0.99), giving $\\mathrm{AI} = 100\\,(0.40\\,\\hat v^3 + 0.10\\,\\hat a + 0.40\\,\\hat g + 0.10\\,\\hat \\ell)$ "
          "after refitting the weights (AUC 0.841 to 0.865 with drivers held out)."),
    ("hh", "Weight selection"),
    ("p", "The weights solve"),
    ("eq", "\\max_{w\\in\\Delta}\\ \\tfrac{1}{3}\\left[\\mathrm{AUC}_{\\mathrm{real}}(w) + "
           "\\mathrm{AUC}_{A/N}(w) + \\mathrm{AUC}_{N/C}(w)\\right]"),
    ("p", "over the simplex $\\Delta$, where the last two terms separate simulated aggressive from normal and normal from "
          "conservative drivers, and $\\mathrm{AUC}(w) = P\\left(\\mathrm{AI}_w(x^+) > \\mathrm{AI}_w(x^-)\\right)$. The "
          "AUC is piecewise constant in $w$, the objective has four local maxima on a 0.05 grid (1,771 candidates) and "
          "real and simulated drivers prefer different weights, so the problem is non-convex and multi-objective and is "
          "solved by exhaustive search; the chosen weights lie on the Pareto front."),
    ("hh", "Memory and cues"),
    ("p", "DriveSafe accumulates events over the whole trip. The index adds an exponentially fading memory"),
    ("eq", "\\tilde x_k(t) = \\frac{\\sum_{t'\\le t} e^{-(t-t')/T_m}\\, x_k(t')}{\\sum_{t'\\le t} e^{-(t-t')/T_m}}"),
    ("p", "with $T_m$ = 5 min, so a second of age $\\Delta$ keeps weight $e^{-\\Delta/T_m}$, and DriveSafe-style cues: share of time more than 15 percent over the limit, share of time below 0.5 s headway, "
          "and counts of harsh braking ($a < -0.19g$) and acceleration ($a > 0.12g$)."),
    ("h", "Reward-Conditioned Labeling Agent"),
    ("p", "Labeling is posed as a sequential decision: each second the agent observes summary features of the terms "
          "seen so far and either waits (1 s or 5 s) or outputs a class $c \\in$ {conservative, normal, aggressive}. With "
          "the danger of a second $d_t = \\max\\left[(1-\\mathrm{TTC}/4)^2, (1-\\tau/1)^2\\right] \\in [0,1]$, the reward is"),
    ("eq", "r_t = \\begin{cases} -\\,c_w\\,(1+\\kappa\\, d_t) & \\text{wait}\\\\ +1 & \\text{correct label}\\\\ "
           "-1 & \\text{wrong label}\\\\ -(1+\\mu \\max_{t'\\le t} d_{t'}) & \\text{missed aggressive}\\end{cases}"),
    ("p", "with default $c_w = 0.002$, $\\kappa = 5$, $\\mu = 2$. To tune the agent without retraining, the knobs "
          "$\\omega = (c_w, \\kappa, \\mu, \\lambda_v, \\lambda_\\ell)$, where $\\lambda_v, \\lambda_\\ell$ scale the formula "
          "weights of speed and lateral offset, are drawn at random every episode and appended to the state; PPO then "
          "optimizes"),
    ("eq", "\\max_\\theta\\ \\mathbb{E}_{\\omega\\sim p(\\omega)}\\ \\mathbb{E}_{\\pi_\\theta(\\cdot\\mid s,\\omega)}\\left[\\sum_t r_t(\\omega)\\right]"),
    ("p", "so a single policy covers every setting. The wait cost sets the price of information: waiting one more "
          "second is worth it only while the expected gain in label accuracy exceeds $c_w(1+\\kappa d_t)$, so a larger "
          "$c_w$ or a dangerous situation makes the agent decide earlier."),
    ("hh", "Score with confidence"),
    ("p", "A second agent outputs a mean $\\mu$ and a spread $\\sigma$ of the aggressiveness $z \\in [0,1]$ every second, "
          "rewarded by the clipped log-likelihood $r = \\max(\\log \\mathcal{N}(z;\\mu,\\sigma^2), -10)/10$. Without the clip,"),
    ("eq", "\\mathbb{E}[\\log \\mathcal{N}] = -\\tfrac12 \\log(2\\pi\\sigma^2) - \\frac{\\mathrm{Var}(z) + (\\mathbb{E}z-\\mu)^2}{2\\sigma^2},"),
    ("p", "whose derivatives vanish at $\\mu = \\mathbb{E}[z\\mid s]$ and $\\sigma^2 = \\mathrm{Var}(z\\mid s)$: the reward is "
          "a proper scoring rule, so the band is honest (too narrow is punished by misses, too wide by low density). On "
          "continuous simulated drivers the agent reaches a rank correlation of 0.88 with the true $z$ after 60 s, with "
          "88 percent of drivers inside the 90 percent band."),
    ("h", "Experiments"),
    ("p", "Real labelled drivers come from the UAH-DriveSet (six drivers, normal and aggressive trips; every driver held "
          "out in turn). Simulated drivers are conservative, normal and aggressive IDM vehicles in SUMO [7] with headways "
          "calibrated on NGSIM US-101, on freeway, urban, merge, roundabout and rain scenarios, and on a German-style "
          "autobahn without speed limit. For unlabelled real trajectories the task is to predict from the first half of a "
          "track whether the vehicle breaks a rule (headway below 0.9 s or 20 percent over the limit in at least half of "
          "the seconds) in the second half."),
    ("table", "AUC, aggressive vs normal, UAH one-minute windows (fitted rows: drivers held out).",
     [["Formulation", "AUC"], ["Continuous terms (this index)", "0.888"], ["DriveSafe-style cues only", "0.900"],
      ["Continuous terms + cues", "0.933"], ["Terms + cues + 5 min memory", "0.951"], ["DriveSafe application", "0.942"]]),
    ("table", "Transfer, AUC on held-out highD recordings (rule test).",
     [["Terms", "US real", "US real + sim", "Germany"], ["$\\hat v$", "0.928", "0.933", "0.935"],
      ["$\\hat v^3$", "0.739", "0.911", "0.935"], ["$\\hat v$ + flow + context", "0.741", "0.930", "0.939"]]),
    ("table", "Labeling agent on the simulated autobahn (trained on US-style roads only), balanced accuracy.",
     [["Agent", "Accuracy", "Decision time"], ["Original state", "72.9 %", ""], ["+ relative signals", "80.8 %", "35.5 s"],
      ["Knob agent, default $\\omega$", "78.7 %", "23.5 s"], ["Knob agent, $c_w = 0.0005$", "81.2 %", "32.4 s"]]),
    ("p", "Table I shows that the continuous terms and the threshold cues are complementary, and a memory recovers most of "
          "the advantage DriveSafe draws from trip-level accumulation. Table II shows that the American recordings "
          "(median 31 km/h) never reach German speeds (median 109 km/h): the curved and context terms then extrapolate "
          "and fail, while adding simulated free-flow traffic restores transfer to within 0.01 of the German fit. Table "
          "III shows that one reward-conditioned agent matches an agent trained for a single setting once its wait-cost "
          "knob is lowered, at the price of about two points at the default setting."),
    ("h", "Limitations and Conclusion"),
    ("p", "UAH labels are per trip, so short windows inside an aggressive trip may be calm; the German data carry no "
          "labels and the rule-breaking proxy is related to, but not identical with, aggressiveness; DriveSafe's scoring "
          "is described from its recorded scores; and the autobahn agent results are simulated. Ongoing work adds weather and "
          "jerk cues as policy inputs, a learned road or country factor, and validation on further real data sets. The "
          "results indicate that a transparent index with learned term shapes and a reward-conditioned agent can be "
          "trained on one country and transferred to another when the training data cover the target speed range."),
]

REFS = [
    "E. Romera, L. M. Bergasa, and R. Arroyo, \"Need data for driver behaviour analysis? Presenting the public UAH-DriveSet,\" in Proc. IEEE ITSC, 2016, pp. 387-392.",
    "R. Krajewski, J. Bock, L. Kloeker, and L. Eckstein, \"The highD dataset: A drone dataset of naturalistic vehicle trajectories on German highways for validation of highly automated driving systems,\" in Proc. IEEE ITSC, 2018, pp. 2118-2125.",
    "U.S. Federal Highway Administration, \"Next Generation Simulation (NGSIM) vehicle trajectories and supporting data,\" 2016.",
    "M. Treiber, A. Hennecke, and D. Helbing, \"Congested traffic states in empirical observations and microscopic simulations,\" Phys. Rev. E, vol. 62, no. 2, pp. 1805-1824, 2000.",
    "Z. Liu et al., \"KAN: Kolmogorov-Arnold networks,\" arXiv:2404.19756, 2024.",
    "J. Schulman, F. Wolski, P. Dhariwal, A. Radford, and O. Klimov, \"Proximal policy optimization algorithms,\" arXiv:1707.06347, 2017.",
    "P. A. Lopez et al., \"Microscopic traffic simulation using SUMO,\" in Proc. IEEE ITSC, 2018, pp. 2575-2582.",
    "T. Moers, L. Vater, R. Krajewski, J. Bock, A. Zlocki, and L. Eckstein, \"The exiD dataset: A real-world trajectory dataset of highly interactive highway scenarios in Germany,\" in Proc. IEEE IV, 2022, pp. 958-964.",
    "A. Abels, D. Roijers, T. Lenaerts, A. Nowe, and D. Steckelmacher, \"Dynamic weights in multi-objective deep reinforcement learning,\" in Proc. ICML, 2019, pp. 11-20.",
]


def tex_text(t):
    parts = re.split(r"(\$[^$]*\$)", t)
    out = []
    for p in parts:
        if p.startswith("$"):
            out.append(p)
        else:
            p = p.replace("&", "\\&").replace("%", "\\%").replace("_", "\\_")
            p = re.sub(r"\"([^\"]*)\"", r"``\1''", p)
            out.append(p)
    return "".join(out)


def to_tex():
    L = ["\\documentclass[conference]{IEEEtran}", "\\usepackage{amsmath,amssymb}", "\\usepackage{cite}",
         "\\begin{document}", f"\\title{{{TITLE}}}", "\\author{"]
    L.append(" \\and ".join(f"\\IEEEauthorblockN{{{n}}}\\IEEEauthorblockA{{{a}}}" for n, a in AUTHORS))
    L += ["}", "\\maketitle", "\\begin{abstract}", tex_text(ABSTRACT), "\\end{abstract}",
          "\\begin{IEEEkeywords}", KEYWORDS, "\\end{IEEEkeywords}"]
    ti = 0
    for b in BODY:
        if b[0] == "h":
            L.append(f"\\section{{{b[1]}}}")
        elif b[0] == "hh":
            L.append(f"\\subsection{{{b[1]}}}")
        elif b[0] == "p":
            L.append(re.sub(r"\[(\d+)\]", r"\\cite{r\1}", tex_text(b[1])) + "\n")
        elif b[0] == "eq":
            L.append(f"\\begin{{equation}}\n{b[1]}\n\\end{{equation}}")
        elif b[0] == "table":
            ti += 1
            rows = b[2]
            spec = "l" + "c" * (len(rows[0]) - 1)
            L += ["\\begin{table}[t]", "\\centering", f"\\caption{{{tex_text(b[1])}}}", f"\\begin{{tabular}}{{{spec}}}",
                  "\\hline", " & ".join(tex_text(c) for c in rows[0]) + " \\\\", "\\hline"]
            L += [" & ".join(tex_text(c) for c in r) + " \\\\" for r in rows[1:]]
            L += ["\\hline", "\\end{tabular}", "\\end{table}"]
    L.append("\\begin{thebibliography}{9}")
    L += [f"\\bibitem{{r{i + 1}}} {tex_text(r)}" for i, r in enumerate(REFS)]
    L += ["\\end{thebibliography}", "\\end{document}"]
    return "\n".join(L)


def to_html():
    css = """
@page { size: A4; margin: 19mm 14mm 25mm 14mm; }
body { font-family: 'Times New Roman', Times, serif; font-size: 10pt; line-height: 1.22; color: #000; }
h1 { font-size: 22pt; font-weight: normal; text-align: center; margin: 0 0 8px; line-height: 1.15; }
.authors { display: flex; justify-content: center; gap: 40px; text-align: center; font-size: 10pt; margin-bottom: 14px; }
.authors .n { font-size: 11pt; }
.authors .a { font-style: italic; font-size: 9pt; max-width: 260px; }
.cols { column-count: 2; column-gap: 6mm; text-align: justify; }
.abs { font-weight: bold; font-size: 9pt; }
.kw { font-weight: bold; font-style: italic; font-size: 9pt; margin-bottom: 6px; }
h2 { font-size: 10pt; font-weight: normal; font-variant: small-caps; text-align: center; margin: 10px 0 4px; }
h3 { font-size: 10pt; font-weight: normal; font-style: italic; margin: 6px 0 3px; }
p { margin: 0 0 4px; text-indent: 1em; }
.eq { display: flex; align-items: center; justify-content: center; margin: 4px 0; position: relative; }
.eq .num { position: absolute; right: 0; }
table { border-collapse: collapse; margin: 4px auto 8px; font-size: 8.5pt; break-inside: avoid; }
td, th { padding: 1px 6px; text-align: center; }
td:first-child, th:first-child { text-align: left; }
thead th { border-top: 1px solid #000; border-bottom: 1px solid #000; font-weight: normal; }
tbody tr:last-child td { border-bottom: 1px solid #000; }
.cap { text-align: center; font-size: 8pt; font-variant: small-caps; margin-top: 6px; break-after: avoid; }
.refs { font-size: 8pt; }
.refs p { text-indent: 0; padding-left: 1.6em; position: relative; }
.refs span { position: absolute; left: 0; }
.note { color: #7a1f2b; font-family: Arial; font-size: 8pt; text-align: center; margin-bottom: 6px; }
"""
    roman = ["I", "II", "III", "IV", "V", "VI", "VII"]
    H = [f"<html><head><meta charset='utf-8'><style>{css}</style>",
         "<script>MathJax={tex:{inlineMath:[['$','$']]},svg:{fontCache:'global'}};</script>",
         "<script src='https://cdnjs.cloudflare.com/ajax/libs/mathjax/3.2.2/es5/tex-svg.min.js'></script></head><body>",
         "<div class='note'>Draft preview (layout approximates IEEEtran; compile paper_draft.tex for the submission format)</div>",
         f"<h1>{html.escape(TITLE)}</h1><div class='authors'>"]
    H += [f"<div><div class='n'>{n}</div><div class='a'>{a}</div></div>" for n, a in AUTHORS]
    H += ["</div><div class='cols'>", f"<p class='abs'><i>Abstract</i>—{html.escape(ABSTRACT)}</p>",
          f"<p class='kw'>Index Terms—{KEYWORDS}</p>"]
    sec = sub = eqn = tab = 0
    for b in BODY:
        if b[0] == "h":
            sub = 0
            H.append(f"<h2>{roman[sec]}. {b[1]}</h2>")
            sec += 1
        elif b[0] == "hh":
            H.append(f"<h3>{chr(65 + sub)}. {b[1]}</h3>")
            sub += 1
        elif b[0] == "p":
            H.append(f"<p>{b[1]}</p>")
        elif b[0] == "eq":
            eqn += 1
            H.append(f"<div class='eq'>$\\displaystyle {b[1]}$<span class='num'>({eqn})</span></div>")
        elif b[0] == "table":
            rows = b[2]
            H.append(f"<div class='cap'>Table {roman[tab]}<br>{b[1]}</div><table><thead><tr>"
                     + "".join(f"<th>{c}</th>" for c in rows[0]) + "</tr></thead><tbody>"
                     + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows[1:]) + "</tbody></table>")
            tab += 1
    H.append("<h2>References</h2><div class='refs'>")
    H += [f"<p><span>[{i + 1}]</span>{html.escape(r)}</p>" for i, r in enumerate(REFS)]
    H.append("</div></div></body></html>")
    return "\n".join(H)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    open(os.path.join(OUT_DIR, "paper_draft.tex"), "w").write(to_tex())
    page = os.path.join(OUT_DIR, "paper_draft_preview.html")
    open(page, "w").write(to_html())
    chrome = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
    subprocess.run([chrome, "--headless", "--disable-gpu", "--no-pdf-header-footer", "--virtual-time-budget=20000",
                    f"--print-to-pdf={os.path.join(OUT_DIR, 'paper_draft_preview.pdf')}", page], capture_output=True)
    print("written", OUT_DIR)


if __name__ == "__main__":
    main()
