"""Plot watermark benchmark results from bench_watermark.py.

Run: uv run --project examples --extra benchmarks python examples/assorted_checks/test_watermark/plot_watermark.py
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
from lib.shared_plotting import STYLE_CONFIG, setup_plot  # noqa: E402

OUTPUT_DIR = Path(__file__).parent / "output"
BACKGROUND = STYLE_CONFIG["background_color"]
PINK = STYLE_CONFIG["primary_color"]
TEAL = STYLE_CONFIG["secondary_color"]
TEXT = STYLE_CONFIG["text_color"]
FONTS = STYLE_CONFIG["font_sizes"]

SERIES = [
    ("wav", "wav / flac / pcm", TEAL, "s"),
    ("opus", "opus", "#9aa0b5", "D"),
    ("mp3", "mp3", PINK, "o"),
    ("aac", "aac", "#ffb703", "^"),
]
ALLOWED = (0.75, 1.5)
HEAT = LinearSegmentedColormap.from_list("heat", [BACKGROUND, "#7a1fd1", PINK, "#ffe3ec"])


def add_legend(ax, loc: str) -> None:
    ax.legend(loc=loc, facecolor=BACKGROUND, edgecolor=TEXT, labelcolor=TEXT, fontsize=FONTS["tick"])


def plot_strength(runs: list[dict]) -> None:
    strengths = sorted({r["strength"] for r in runs})
    fig, ax = plt.subplots(figsize=(12, 7))
    ax.axvspan(*ALLOWED, color=TEXT, alpha=0.06)
    ax.text(ALLOWED[1] - 0.01, 0.03, "WATERMARK_STRENGTH range", ha="right", color=TEXT, fontsize=FONTS["tick"], alpha=0.8)
    ax.axvline(1.0, color=TEXT, linestyle="--", linewidth=1.5, alpha=0.7)
    ax.text(1.01, 0.09, "default", color=TEXT, fontsize=FONTS["tick"], alpha=0.8)
    for key, label, color, marker in SERIES:
        picked = [r for r in runs if r["format"] == key]
        ax.scatter([r["strength"] for r in picked], [r["score"] for r in picked], color=color, alpha=0.25, s=30)
        means = [np.mean([r["score"] for r in picked if r["strength"] == s]) for s in strengths]
        ax.plot(strengths, means, marker=marker, color=color, label=label, linewidth=2.5, markersize=8)

    labels = []
    for s in strengths:
        below = [r["db_below_speech"] for r in runs if r["strength"] == s]
        labels.append("off" if s == 0 else f"{s:g}\n-{np.mean(below):.0f} dB")
    setup_plot(
        fig,
        ax,
        "Watermark Detection vs Strength",
        xlabel="Strength (mark level relative to speech)",
        ylabel="Detector score",
    )
    ax.set_xticks(strengths, labels)
    ax.set_ylim(-0.04, 1.04)
    add_legend(ax, "upper left")
    voices = len({r["voice"] for r in runs})
    fig.text(0.5, 0.01, f"Mean of {voices} voices, dots are single clips. Score is the share of the clip flagged.",
             ha="center", color=TEXT, fontsize=FONTS["text"], alpha=0.7)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    save(fig, "watermark_strength.png")


def plot_spectrogram(example) -> None:
    plain, marked = example["plain"] / 32768, example["marked"] / 32768
    fig, axes = plt.subplots(2, 2, figsize=(15, 7.5), sharex=True, layout="constrained")
    *spectrograms, detector = axes.flat
    panels = [(plain, "Original"), (marked, "Watermarked"), (marked - plain, "Watermark Only")]
    for ax, (samples, title) in zip(spectrograms, panels):
        with np.errstate(divide="ignore"):
            *_, image = ax.specgram(samples, NFFT=1024, Fs=24000, noverlap=768, cmap=HEAT, vmin=-120, vmax=-40)
        setup_plot(fig, ax, title, ylabel="Frequency (kHz)")
        ax.set_yticks([0, 4000, 8000, 12000], ["0", "4", "8", "12"])
    bar = fig.colorbar(image, ax=axes, pad=0.015, aspect=35)
    bar.set_label("Level (dB)", color=TEXT, fontsize=FONTS["label"])
    bar.ax.tick_params(colors=TEXT, labelsize=FONTS["tick"])

    step = 400
    for key, label, color in [("marked_score", "Watermarked", TEAL), ("plain_score", "Original", PINK)]:
        blocks = len(example[key]) // step
        scores = example[key][: blocks * step].reshape(blocks, step).mean(axis=1)
        detector.plot((np.arange(blocks) + 0.5) * step / 16000, scores, color=color, linewidth=2, label=label)
    setup_plot(fig, detector, "Detector Score", ylabel="Score")
    detector.set_ylim(-0.05, 1.05)
    detector.set_xlim(0, len(plain) / 24000)
    add_legend(detector, "center left")
    for ax in axes[1]:
        ax.set_xlabel("Time (seconds)", color=TEXT, fontsize=FONTS["label"])
    fig.get_layout_engine().set(h_pad=0.12, w_pad=0.12)
    save(fig, "watermark_spectrogram.png", dpi=100)


def save(fig, name: str, dpi: int = 200) -> None:
    fig.savefig(OUTPUT_DIR / name, dpi=dpi)
    plt.close(fig)
    print(f"wrote {OUTPUT_DIR / name}")


def main() -> int:
    report = OUTPUT_DIR / "bench_report.json"
    if not report.exists():
        print(f"no report at {report}, run bench_watermark.py first")
        return 1
    plot_strength(json.loads(report.read_text()))
    plot_spectrogram(np.load(OUTPUT_DIR / "example.npz"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
