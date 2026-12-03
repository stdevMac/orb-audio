"""Command line entry point: ``orb-generate``."""

from __future__ import annotations

import argparse
import json
import sys

from .api import DEFAULT_PLANNER, generate, save_wav


def _master_line(report: dict) -> str:
    """One line saying what the mastering reached."""
    if report.get("mode") == "silent":
        return f"master {report['preset']}: silent input, left as it is"
    line = (
        f"master {report['preset']}: {report['lufs']:.1f} LUFS integrated, "
        f"{report['momentary_max_lufs']:.1f} LUFS max momentary, {report['true_peak_dbtp']:.2f} dBTP, "
        f"gain {report['gain_db']:+.1f} dB, limiter -{report['gain_reduction_db']:.1f} dB"
    )
    if not report["on_target"]:
        line += f" ({report['error_lu']:+.1f} LU from target on {report['mode']} loudness"
        line += f", stopped by {report['limited_by']})" if report["limited_by"] else ")"
    return line


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="orb-generate",
        description="Caption -> 48 kHz WAV through the ORB planner and DSP renderer.",
    )
    ap.add_argument("caption", help="a caption in the ORB grammar")
    ap.add_argument("--out", default="cue.wav")
    ap.add_argument("--planner", default=DEFAULT_PLANNER)
    ap.add_argument("--detail", default=None, help="optional CC BY-NC detail weights")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--strength", type=float, default=1.0)
    ap.add_argument("--json", action="store_true", help="print the spec and audit as JSON")
    ap.add_argument(
        "--master",
        default="none",
        choices=["none", "streaming", "mobile", "game", "ebu", "atsc"],
        help="delivery preset: streaming -14 LUFS/-1 dBTP, mobile -16/-1, game -18/-3, "
        "ebu -23/-1, atsc -24/-2 (default: none, the mix as rendered)",
    )
    ap.add_argument("--bits", type=int, default=16, choices=[16, 24, 32], help="16 or 24-bit PCM, or 32-bit float")
    ap.add_argument(
        "--dither",
        default="auto",
        choices=["auto", "none", "tpdf", "shaped"],
        help="16-bit dither. auto: TPDF with a delivery preset, none without one or with --master game",
    )
    args = ap.parse_args(argv)

    out = generate(
        args.caption,
        planner_path=args.planner,
        detail_path=args.detail,
        seed=args.seed,
        strength=args.strength,
        master=args.master,
    )
    if args.dither == "auto":
        from .render.master import default_dither

        args.dither = default_dither(args.master)
    save_wav(out["audio"], args.out, bits=args.bits, dither=args.dither, seed=args.seed)
    report = out.get("master")

    if args.json:
        payload = {"spec": out["spec"], "audit": out["audit"]}
        if report is not None:
            payload["master"] = report
        print(json.dumps(payload, indent=2))
    else:
        audit = out["audit"]
        print(f"wrote {args.out}")
        print(
            f"peak={audit['peak']:.3f} rms={audit['rms_dbfs']:.1f} dBFS "
            f"pass={audit['passes']}"
        )
        if report is not None:
            print(_master_line(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
