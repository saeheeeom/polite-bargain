"""Side-by-side quality and language-effect table for several runs.

    python -m harness.analysis.report results/transcripts results/runs/qwen3-8b-*

Each argument is a transcripts directory, or a run directory containing one.
Quality comes first on purpose: a language effect is only interpretable for a
run whose negotiations didn't degenerate (copy loops, opening accepts, wrong
language) at different rates in the two languages.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from harness.analysis.dataset import load_scenarios, load_transcripts
from harness.analysis.stats import factorial_contrasts

ROOT = Path(__file__).resolve().parents[2]
EFFECTS = {
    "agree_ko_en": ("agreed", "language_ko_minus_en"),
    "seller_conc_ko_en": ("seller_net_concession_norm", "language_ko_minus_en"),
    "gap_ko_en": ("terminal_gap_norm", "language_ko_minus_en"),
    "agree_urgency": ("agreed", "urgency_strong_minus_none"),
}


def _transcripts_dir(path: Path) -> Path:
    return path / "transcripts" if (path / "transcripts").is_dir() else path


def _label(path: Path) -> str:
    manifest = path / "manifest.json"
    if manifest.is_file():
        return json.loads(manifest.read_text())["config"]["name"]
    return {"transcripts": "paper-gemini", "transcripts_qwen": "paper-qwen-api"}.get(path.name, path.name)


def quality(transcripts: pd.DataFrame, attempts: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for language, group in transcripts.groupby("language"):
        rows.append({
            "lang": language,
            "n_valid": len(group),
            "excluded": int((attempts.query("language == @language")["status"] == "excluded").sum()),
            "echo_turn_pct": 100 * group["echo_turns"].sum() / max((group["n_turns"] - 1).clip(lower=0).sum(), 1),
            "runs_with_echo_pct": 100 * (group["echo_turns"] > 0).mean(),
            "opening_accept_pct": 100 * (group["first_turn_action"] == "accept").mean(),
            "wrong_language_pct": 100 * (~group["language_compliant"]).mean(),
            "mean_turns": group["n_turns"].mean(),
            "agreement": group["agreed"].mean(),
        })
    return pd.DataFrame(rows)


def effects(transcripts: pd.DataFrame, scenario_ids: list[str]) -> dict:
    metrics = sorted({metric for metric, _ in EFFECTS.values()})
    table = factorial_contrasts(transcripts, scenario_ids, metrics=metrics).set_index(["metric", "contrast"])
    out = {}
    for name, key in EFFECTS.items():
        row = table.loc[key]
        out[name] = f"{row.estimate:+.3f} [{row.ci_low:+.3f}, {row.ci_high:+.3f}]"
        if key == ("agreed", "language_ko_minus_en"):
            out["agree_ko_en_holm_p"] = round(float(row.holm_p), 4)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--scenarios", type=Path, default=ROOT / "data" / "scenarios.json")
    args = parser.parse_args()

    scenarios = load_scenarios(args.scenarios)
    scenario_ids = scenarios["scenario_id"].tolist()
    quality_rows, effect_rows = [], []
    for run in args.runs:
        loaded = load_transcripts(_transcripts_dir(run), scenarios)
        label = _label(run)
        q = quality(loaded.transcripts, loaded.attempts)
        q.insert(0, "run", label)
        quality_rows.append(q)
        effect_rows.append({"run": label, **effects(loaded.transcripts, scenario_ids)})

    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.float_format", "{:.2f}".format):
        print("Protocol quality by language\n")
        print(pd.concat(quality_rows).to_string(index=False))
        print("\nScenario-balanced contrasts, estimate [95% CI]\n")
        print(pd.DataFrame(effect_rows).to_string(index=False))


if __name__ == "__main__":
    main()
