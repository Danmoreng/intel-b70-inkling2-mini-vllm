#!/usr/bin/env python3
"""Plot a validated single-client R12 replay, with an optional revision comparison."""

import argparse
from collections import defaultdict
from datetime import datetime
import json
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, StrMethodFormatter


INK = "#142437"
MUTED = "#475971"
PALE = "#edf2f7"
GRID = "#e4eaf1"
BEFORE = "#7b8da6"
DECODE = "#087f70"
PREFILL = "#2558b7"


def groups(data, comparison):
    waves = defaultdict(list)
    if comparison:
        for pair in data["pairs"]:
            after = pair["after"]
            if after.get("visible_output", True):
                waves[after["scenario"]].append((pair["before"], after))
    else:
        for wave in data["waves"]:
            if wave.get("visible_output", True):
                waves[wave["scenario"]].append((None, wave))
    if not waves:
        raise ValueError("Expected at least one measured context group")

    def actual_tokens(pairs):
        return median(after["prompt_tokens"] for _, after in pairs)

    return sorted(waves.values(), key=actual_tokens)


def panel(ax, batches, field, title, unit, color, comparison):
    ax.set_title(title, loc="left", color=INK, fontsize=15, fontweight="bold", pad=12)
    ax.set_ylabel(unit, color=MUTED, fontsize=9)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(color=GRID, labelcolor=MUTED, labelsize=9, length=0, pad=8)
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.grid(axis="y", color=GRID, linewidth=0.9)
    ax.set_axisbelow(True)

    ticks = []
    old_values = []
    new_values = []
    for pairs in batches:
        tokens = median(after["prompt_tokens"] for _, after in pairs)
        count = f"{tokens:,.0f}" if tokens == int(tokens) else f"{tokens:,.1f}"
        ticks.append(f"{count}\nn={len(pairs)}")
        new_values.append(median(after[field] for _, after in pairs))
        if comparison:
            old_values.append(median(before[field] for before, _ in pairs))
    upper = max(old_values + new_values)
    ax.set_ylim(0, upper * (1.30 if comparison else 1.18))
    width = 0.36 if comparison else min(0.58, 3.4 / len(ticks))
    ax.set_xticks(range(len(ticks)), ticks)
    ax.set_xlabel("Actual Inkling input tokens per request (median)", color=MUTED, fontsize=9, labelpad=12)
    precision = 1 if field == "decode_tps" else 0
    label_size = 10 if len(ticks) <= 4 else 8

    for i, after in enumerate(new_values):
        new_x = i + width / 2 if comparison else i
        ax.bar(new_x, after, width * 0.9, color=color, zorder=2)
        ax.text(new_x, after + upper * 0.022, f"{after:,.{precision}f}",
                ha="center", color=color, fontsize=label_size, fontweight="bold")
        if comparison:
            before = old_values[i]
            old_x = i - width / 2
            ax.bar(old_x, before, width * 0.9, color=BEFORE, zorder=2)
            ax.text(old_x, before + upper * 0.022, f"{before:,.{precision}f}",
                    ha="center", color=MUTED, fontsize=label_size)
            change = 100 * (after / before - 1)
            ax.text(i, max(before, after) + upper * 0.12, f"{change:+.1f}%",
                    ha="center", color=INK, fontsize=label_size, fontweight="bold")


def draw(data, output, comparison):
    batches = groups(data, comparison)
    width = max(11, 1.5 * len(batches))
    stacked = comparison and len(batches) > 4
    if stacked:
        fig, (prefill, decode) = plt.subplots(2, 1, figsize=(width, 8.25), sharex=True, facecolor=PALE)
        fig.subplots_adjust(left=0.09, right=0.965, bottom=0.18, top=0.68, hspace=0.48)
    else:
        fig, (prefill, decode) = plt.subplots(1, 2, figsize=(width, 5.9), facecolor=PALE)
        fig.subplots_adjust(left=0.09, right=0.965, bottom=0.23, top=0.68, wspace=0.30)
    fig.text(0.065, 0.91, "Inkling 2 Mini EXL3 on Intel Arc Pro B70",
             fontsize=25, color=INK, fontweight="bold")
    after = datetime.fromisoformat(data["after_start"] if comparison else data["start"])
    if comparison:
        before = datetime.fromisoformat(data["before_start"])
        heading = f"Matched source-review replay · {before:%d %b %Y} vs {after:%d %b %Y}"
    else:
        heading = f"{after:%d %b %Y} · R12 source-review replay"
    fig.text(0.065, 0.848, heading, fontsize=13, color=INK)
    fig.text(0.065, 0.798, f"{data['power_w']} W  ·  1 serving slot  ·  Adaptive DSpark-7  ·  T=1.0  ·  1,024 output tokens",
             fontsize=10, color=MUTED)
    if comparison:
        fig.text(0.065, 0.743, f"■  {before:%d %b} baseline", fontsize=10, color=BEFORE)
        fig.text(0.253, 0.743, f"■  {after:%d %b} optimized", fontsize=10, color=INK, fontweight="bold")
    panel(prefill, batches, "prefill_tps", "Cold prefill", "Input tokens/s", PREFILL, comparison)
    panel(decode, batches, "decode_tps", "Active decode", "Output tokens/s", DECODE, comparison)
    if stacked:
        prefill.set_xlabel("")
        prefill.tick_params(labelbottom=False)
    coverage = "Pilot with three context groups" if len(batches) == 3 else f"{len(batches)} context groups"
    description = "Same prompts, seeds and sampling settings" if comparison else "Frozen R12 code-review prompts"
    fig.text(0.065, 0.075, f"{coverage}  ·  {description}  ·  n is the number of requests per build",
             fontsize=9, color=MUTED)
    excluded = len(data["pairs" if comparison else "waves"]) - sum(map(len, batches))
    footnotes = []
    if excluded:
        sample = "pair" if comparison else "request"
        samples = sample if excluded == 1 else f"{sample}s"
        footnotes.append(f"Excluded {excluded} {samples} with no visible output.")
    if len(batches[-1]) == 1:
        footnotes.append("The longest context shown is a single timed observation.")
    if footnotes:
        fig.text(0.065, 0.041, " ".join(footnotes), fontsize=9, color=MUTED)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=165, facecolor=fig.get_facecolor())
    plt.close(fig)


def draw_serving_lines(data, baseline, output):
    reference = {
        (wave["scenario"], wave["repeat"]): wave
        for wave in baseline["measured"]["Inkling"]
        if wave["clients"] == 1
    }
    pairs = []
    identities = ("source_sha256", "workload_sha256", "prompt_tokens", "output_tokens")
    for after in data["waves"]:
        key = (after["scenario"], after["repeat"])
        before = reference.pop(key, None)
        if before is None or any(before[field] != after[field] for field in identities):
            raise ValueError(f"No matching archived R12 request for {key}")
        pairs.append({"before": before, "after": after})

    batches = groups({"pairs": pairs}, comparison=True)
    tokens = [median(after["prompt_tokens"] for _, after in batch) for batch in batches]
    prefill_rates = [median(after["prefill_tps"] for _, after in batch) for batch in batches]
    old_rates = [median(before["decode_tps"] for before, _ in batch) for batch in batches]
    new_rates = [median(after["decode_tps"] for _, after in batch) for batch in batches]
    old_date = datetime.fromisoformat(baseline["start"])
    new_date = datetime.fromisoformat(data["start"])

    fig, (prefill, decode) = plt.subplots(2, 1, sharex=True, figsize=(11.6, 7.4), facecolor=PALE)
    fig.subplots_adjust(left=0.098, right=0.963, bottom=0.15, top=0.74, hspace=0.44)
    fig.text(0.065, 0.925, "Inkling 2 Mini EXL3 on Intel Arc Pro B70",
             fontsize=23, color=INK, fontweight="bold")
    fig.text(0.065, 0.874, "Cold prefill and active decode on matched R12 source-review requests",
             fontsize=13, color=INK)
    fig.text(0.065, 0.832,
             f"{data['power_w']} W  ·  1 serving slot  ·  Adaptive DSpark-7  ·  T=1.0  ·  1,024 output tokens",
             fontsize=10, color=MUTED)

    for ax, title, unit in (
        (prefill, f"Cold prefill · {new_date:%d %b} optimized", "Input tokens/s"),
        (decode, "Active decode", "Output tokens/s"),
    ):
        ax.set_title(title, loc="left", color=INK, fontsize=12, fontweight="bold", pad=8)
        ax.set_ylabel(unit, color=MUTED, fontsize=10, labelpad=10)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(which="both", color=GRID, labelcolor=MUTED, labelsize=9, length=0, pad=8)
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.grid(axis="y", color=GRID, linewidth=0.9)
        ax.set_axisbelow(True)

    decode.set_xscale("log")
    decode.set_xlim(tokens[0] / 1.28, tokens[-1] * 1.28)
    decode.set_xticks(tokens, [f"{count:,.0f}" for count in tokens])
    decode.set_xlabel("Actual input tokens per request (log scale)", color=MUTED, fontsize=10, labelpad=12)
    fig.align_ylabels()

    prefill.set_ylim(min(prefill_rates) * 0.90, max(prefill_rates) * 1.10)
    prefill.plot(tokens, prefill_rates, color=PREFILL, marker="o", markersize=5, linewidth=2.5)
    decode.set_ylim(min(old_rates + new_rates) * 0.78, max(old_rates + new_rates) * 1.15)
    decode.plot(tokens, new_rates, color=DECODE, marker="o", markersize=5,
                linewidth=2.5, label=f"{new_date:%d %b} optimized", zorder=3)
    decode.plot(tokens, old_rates, color="#80858d", linestyle="--", marker="o",
                markerfacecolor="white", markersize=5, linewidth=1.8,
                label=f"{old_date:%d %b} baseline")
    decode.legend(loc="upper right", frameon=False, labelcolor=INK, fontsize=9)

    coverage = f"{sum(map(len, batches))} matched requests across {len(batches)} context groups"
    if len(batches[-1]) == 1:
        coverage += "  ·  Longest context n=1"
    fig.text(0.065, 0.043, f"Group medians  ·  {coverage}", fontsize=9, color=MUTED)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=165, facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--comparison", action="store_true", help="Plot both builds from matched-waves.json.")
    mode.add_argument("--decode-baseline", type=Path, metavar="WAVES",
                      help="Plot current prefill and compare decode with the archived R12 waves.json.")
    args = parser.parse_args()
    data = json.loads(args.input.read_text())
    if args.decode_baseline is not None:
        draw_serving_lines(data, json.loads(args.decode_baseline.read_text()), args.output)
    else:
        draw(data, args.output, args.comparison)


if __name__ == "__main__":
    main()
