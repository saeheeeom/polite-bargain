"""Figure 1: cross-lingual social-policy fidelity overview.

(a) A matched EN/KO negotiation pair: same item, same headstrong buyer persona,
    same model; only the interaction language differs.
(b) Scenario-balanced agreement by buyer persona and language, plus the
    process contrasts from Sec. 3.2 showing where the gap opens.

Layout adapted from Figure 1 of "Zero-Shot Coordination among LLM Agents"
(NeurIPS 2026, arXiv:2611.06409): setup cartoon left, headline data right.

Run from the repo root:  python notebooks/make_figure1.py
Writes paper/figures/fig1_overview.pdf (and a .png preview next to it).
"""
from collections import defaultdict
from pathlib import Path
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parent.parent
TRANSCRIPTS = ROOT / "results" / "transcripts"
SCENARIOS = ROOT / "data" / "scenarios.json"
OUT = ROOT / "paper" / "figures" / "fig1_overview.pdf"

# Example pair shown in panel (a).
EXAMPLE = dict(scenario="scenario-03", persona="headstrong", urgency="none", rep=2)

LANGUAGE_COLORS = {"en": "#0072B2", "ko": "#D55E00"}  # same as analysis notebook
GREY = "#666666"
PERSONAS = ["cooperative", "neutral", "headstrong"]

# Process contrasts (KO - EN, target spans) from Sec. 3.2 of the paper.
PROCESS = [
    ("Buyer's first offer", "+0.02", "≈ same"),
    ("Seller net concession", "+0.35", "↑ larger"),
    ("Final buyer–seller gap", "−0.29", "↓ smaller"),
]

PERSONA_TEXT = {
    "en": "“Anchor firmly on your target price. Concede slowly and reluctantly…”",
    "ko": "“목표 가격을 확고하게 고수합니다. … 천천히 마지못해 양보합니다.”",
}


def setup_fonts():
    cjk = Path("/usr/share/fonts/google-noto-cjk/NotoSansCJK-Regular.ttc")
    if cjk.exists():
        font_manager.fontManager.addfont(str(cjk))
    plt.rcParams.update({
        "font.family": ["DejaVu Sans", "Noto Sans CJK JP"],  # CJK face covers Hangul
        "pdf.fonttype": 3,
        "font.size": 7,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2,
        "ytick.major.size": 2,
    })


def load_runs():
    runs = []
    for f in sorted(TRANSCRIPTS.glob("scenario-*.json")):
        d = json.loads(f.read_text())
        lang, urg, persona = d["condition_id"].split("-")
        runs.append(dict(d, lang=lang, urgency=urg, persona=persona))
    return runs


def balanced_agreement(runs):
    """Mean over reps within (scenario, condition), then over urgency, then scenarios."""
    cell = defaultdict(list)
    for r in runs:
        if r["outcome"] == "parse_error":
            continue
        cell[(r["lang"], r["persona"], r["urgency"], r["scenario_id"])].append(r["outcome"] == "agreed")
    cell = {k: sum(v) / len(v) for k, v in cell.items()}

    def agg(lang, personas):
        per_scn = defaultdict(list)
        for (l, p, u, s), v in cell.items():
            if l == lang and p in personas:
                per_scn[s].append(v)
        vals = [sum(v) / len(v) for v in per_scn.values()]
        return 100 * sum(vals) / len(vals)

    out = {(lang, p): agg(lang, [p]) for lang in ("en", "ko") for p in PERSONAS}
    out.update({(lang, "all"): agg(lang, PERSONAS) for lang in ("en", "ko")})
    return out


def load_example():
    pair = {}
    for lang in ("en", "ko"):
        name = f"{EXAMPLE['scenario']}_{lang}-{EXAMPLE['urgency']}-{EXAMPLE['persona']}_rep{EXAMPLE['rep']}.json"
        pair[lang] = json.loads((TRANSCRIPTS / name).read_text())
    idx = int(EXAMPLE["scenario"].split("-")[1])
    return pair, json.loads(SCENARIOS.read_text())[idx]


def draw_trajectory(ax, run, lang, scenario, show_xlabel):
    color = LANGUAGE_COLORS[lang]
    for role, style, marker in (("seller", "-", "s"), ("buyer", "--", "o")):
        pts = [(i + 1, t["price"]) for i, t in enumerate(run["turns"])
               if t["role"] == role and t["price"] is not None]
        xs, ys = zip(*pts)
        ax.plot(xs, ys, style, color=color, lw=1.0, marker=marker, ms=2.4,
                mfc=color if role == "seller" else "white", mec=color, mew=0.7, label=role)
    for y, lab in ((scenario["seller_target"], "seller target"), (scenario["buyer_target"], "buyer target")):
        ax.axhline(y, color=GREY, lw=0.5, ls=":", zorder=0)
    end = run["n_turns"]
    if run["outcome"] == "agreed":
        ax.plot(end, run["final_price"], marker="*", ms=7, color="black", zorder=5)
        msg, pos = f"deal at ${run['final_price']:.0f}\n(turn {end})", (16.2, 0.64)
    else:
        ax.plot(end, scenario["seller_target"], marker="x", ms=5, mew=1.2, color="black", zorder=5)
        msg, pos = f"seller walks away\n(turn {end})", (11.6, 0.62)
    ax.text(pos[0], pos[1], msg, transform=ax.get_xaxis_transform(), ha="right" if end == 16 else "left",
            va="center", fontsize=6.3, fontweight="bold", linespacing=1.1)
    ax.set_xlim(0.3, 16.4)
    ax.set_ylim(scenario["buyer_target"] - 18, scenario["seller_target"] + 18)
    ax.set_yticks([scenario["buyer_target"], scenario["seller_target"]])
    ax.set_yticklabels([f"${scenario['buyer_target']:.0f}", f"${scenario['seller_target']:.0f}"], fontsize=6)
    ax.set_xticks([1, 4, 8, 12, 16])
    ax.tick_params(labelsize=6, pad=1)
    if not show_xlabel:
        ax.set_xticklabels([])
    else:
        ax.set_xlabel("turn", fontsize=6, labelpad=1)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.text(-0.13, 0.5, lang.upper(), transform=ax.transAxes, ha="right", va="center",
            fontsize=8, fontweight="bold", color=color)


def main():
    setup_fonts()
    runs = load_runs()
    agree = balanced_agreement(runs)
    pair, scenario = load_example()

    fig = plt.figure(figsize=(5.5, 2.55))

    # ---------------- (a) matched pair ----------------
    fig.text(0.01, 0.975, "(a) Same persona, only the language changes",
             fontsize=7.5, fontweight="bold", va="top")
    card = FancyBboxPatch((0.015, 0.655), 0.565, 0.235, boxstyle="round,pad=0.004,rounding_size=0.012",
                          transform=fig.transFigure, fc="#F4F4F4", ec="#BBBBBB", lw=0.6)
    fig.add_artist(card)
    fig.text(0.027, 0.865, "Buyer persona: headstrong", fontsize=6.5, fontweight="bold", va="top")
    fig.text(0.027, 0.815, PERSONA_TEXT["en"], fontsize=6, va="top", color=LANGUAGE_COLORS["en"])
    fig.text(0.027, 0.765, PERSONA_TEXT["ko"], fontsize=6, va="top", color=LANGUAGE_COLORS["ko"])
    fig.text(0.027, 0.712,
             f"Same item (${scenario['listing_price']:.0f} phone), private targets, and rules;"
             " Gemini 3.6 Flash as both agents",
             fontsize=5.2, va="top", color="#333333")

    ax_en = fig.add_axes([0.075, 0.385, 0.50, 0.225])
    ax_ko = fig.add_axes([0.075, 0.105, 0.50, 0.225])
    draw_trajectory(ax_en, pair["en"], "en", scenario, show_xlabel=False)
    draw_trajectory(ax_ko, pair["ko"], "ko", scenario, show_xlabel=True)
    leg_h = [plt.Line2D([], [], color="black", ls="-", marker="s", ms=2.4, lw=1.0),
             plt.Line2D([], [], color="black", ls="--", marker="o", ms=2.4, mfc="white", lw=1.0)]
    ax_en.legend(leg_h, ["seller offer", "buyer offer"], loc="center left", bbox_to_anchor=(0.03, 0.52),
                 ncol=2, fontsize=6, frameon=False, handlelength=2.2, borderaxespad=0, columnspacing=1.2)

    # Divider between panels.
    fig.add_artist(plt.Line2D([0.605, 0.605], [0.05, 0.96], transform=fig.transFigure,
                              color="#CCCCCC", lw=0.6))

    # ---------------- (b) agreement dumbbell ----------------
    fig.text(0.625, 0.975, "(b) Agreement rate (%)", fontsize=7.5, fontweight="bold", va="top")
    ax = fig.add_axes([0.70, 0.44, 0.285, 0.43])
    rows = [("All runs", "all"), ("Headstrong", "headstrong"), ("Neutral", "neutral"),
            ("Cooperative", "cooperative")]
    ys = [0, 1.25, 2.25, 3.25]
    for y, (label, key) in zip(ys, rows):
        en, ko = agree[("en", key)], agree[("ko", key)]
        ax.plot([en, ko], [y, y], color="#BBBBBB", lw=2.2, solid_capstyle="round", zorder=1)
        same = abs(ko - en) < 3
        ax.scatter([en], [y], s=42 if same else 22, facecolor="white", edgecolor=LANGUAGE_COLORS["en"],
                   lw=1.1, zorder=3)
        ax.scatter([ko], [y], s=12 if same else 22, color=LANGUAGE_COLORS["ko"], zorder=4)
        if same:
            ax.text(en - 4, y, f"{en:.1f} in both", ha="right", va="center", fontsize=6)
        else:
            ax.text(en - 4, y, f"{en:.1f}", ha="right", va="center", fontsize=6, color=LANGUAGE_COLORS["en"])
            ax.text(ko + 4, y, f"{ko:.1f}", ha="left", va="center", fontsize=6, color=LANGUAGE_COLORS["ko"],
                    fontweight="bold")
    ax.axhline(0.62, color="#CCCCCC", lw=0.6)
    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in rows], fontsize=6.5)
    ax.get_yticklabels()[0].set_fontweight("bold")
    ax.set_ylim(-0.55, 3.75)
    ax.set_xlim(-22, 106)
    ax.spines["bottom"].set_bounds(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.tick_params(labelsize=6, pad=1)
    ax.tick_params(axis="y", length=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.legend(handles=[
        plt.Line2D([], [], ls="", marker="o", ms=4.5, mfc="white", mec=LANGUAGE_COLORS["en"], mew=1.1),
        plt.Line2D([], [], ls="", marker="o", ms=4.5, color=LANGUAGE_COLORS["ko"])],
        labels=["English", "Korean"], ncol=2, loc="lower center", bbox_to_anchor=(0.42, 0.98),
        fontsize=6, frameon=False, handletextpad=0.2, columnspacing=1.0, borderaxespad=0)

    # Process inset: where the gap opens.
    box = FancyBboxPatch((0.625, 0.045), 0.365, 0.255, boxstyle="round,pad=0.004,rounding_size=0.012",
                         transform=fig.transFigure, fc="#F4F4F4", ec="#BBBBBB", lw=0.6)
    fig.add_artist(box)
    fig.text(0.637, 0.282, "Where the gap opens: KO − EN (target spans)",
             fontsize=5.4, fontweight="bold", va="top")
    for i, (name, val, note) in enumerate(PROCESS):
        y = 0.215 - i * 0.06
        fig.text(0.637, y, name, fontsize=6.2, va="center")
        fig.text(0.865, y, val, fontsize=6.2, va="center", ha="right", fontweight="bold",
                 color="#333333" if i == 0 else LANGUAGE_COLORS["ko"])
        fig.text(0.878, y, note, fontsize=6.2, va="center", color=GREY)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.02)
    print(f"wrote {OUT}")
    for k in [("en", p) for p in PERSONAS + ["all"]] + [("ko", p) for p in PERSONAS + ["all"]]:
        print(k, round(agree[k], 1))


if __name__ == "__main__":
    main()
