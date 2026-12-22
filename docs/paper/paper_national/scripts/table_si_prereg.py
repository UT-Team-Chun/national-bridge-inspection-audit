"""Supplementary Table 5 of the flagship: pre-registration audit trail, data state at freeze, and
third-party timestamps (GitHub push events and OpenTimestamps Bitcoin block anchors).

    python3 scripts/table_si_prereg.py   # from docs/paper/paper_national; writes figures/si_table_prereg.tex
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
M = HERE.parent.parent / "research" / "measurements"


def _fmt_utc(iso: str) -> str:
    # e.g. "2026-12-01T10:31:37Z" -> "2026-12-01 10:31:37"
    return iso.replace("T", " ").replace("Z", "").replace("+00:00", "")


def main() -> None:
    plans = {
        p["plan"]: p
        for p in json.loads((M / "plan_push_activity_20261207.json").read_text(encoding="utf-8"))[
            "plans"
        ]
    }
    kanto_pushes = json.loads(
        (M / "kanto_s1_push_activity_20261207.json").read_text(encoding="utf-8")
    )["events"]
    reg_pushes = {
        e["payload"]["head"][:7]: e["created_at"]
        for e in json.loads(
            (M / "national_registry/github_push_events_20261202.json").read_text(encoding="utf-8")
        )["events"]
    }
    conf_pushes = {
        e["after"][:7]: e["timestamp"]
        for e in json.loads(
            (M / "national_s1_confirm/github_push_activity_20261207.json").read_text(
                encoding="utf-8"
            )
        )
    }
    req = json.loads(
        (M / "xroad_request_log_summary_20261207.json").read_text(encoding="utf-8")
    )["by_endpoint_year"]
    v1_manifest_path = M / "national_registry/v1/manifest.json"
    v1_manifest_sha = hashlib.sha256(v1_manifest_path.read_bytes()).hexdigest()
    v1_manifest = json.loads(v1_manifest_path.read_text(encoding="utf-8"))
    v1_forecast_sha = v1_manifest["sha256"]["registry"]
    assert v1_manifest_sha.startswith("9f24067e27b9")
    assert v1_forecast_sha.startswith("861d9d9e0925")

    kanto_s1 = plans["Kanto photograph audit (S1)"]
    kanto_res_ts = _fmt_utc(kanto_pushes[1]["timestamp"])
    kanto_s2 = plans["Kanto forecast with earlier photographs (S2)"]
    kanto_s78 = plans["Kanto records only (S7, S8)"]
    nat_frozen = plans["National audit, nine regions (frozen)"]
    nat_amend = plans["National audit, nine regions (amended)"]
    chubu = plans["Chubu replication"]
    fy25 = plans["FY2025 cohort"]
    fy25_b = plans["FY2025 cohort, first addendum"]
    fy25_s = plans["FY2025 cohort, second addendum"]

    first_pdf24 = _fmt_utc(req["pdf/2024"]["first"])
    first_pdf25 = _fmt_utc(req["pdf/2025"]["first"])

    rows = [
        (
            "Kanto forecast with earlier photographs",
            f"\\texttt{{{kanto_s2['plan_commit'][:7]}}} / {_fmt_utc(kanto_s2['push_of_freezing_commit']['timestamp'])}",
            "Embeddings being computed on Kanto sites; no confirmation outcome scored (author attestation).",
            f"Saved GitHub push record (private repo at freeze); plan sha256 \\texttt{{{kanto_s2['plan_sha256'][:12]}}}.",
        ),
        (
            "Kanto photograph audit (confirmation half)",
            f"\\texttt{{{kanto_s1['plan_commit'][:7]}}} / {_fmt_utc(kanto_s1['push_of_freezing_commit']['timestamp'])}",
            f"Exploration half seen; confirmation-half rater answers already on disk; no confirmation audit statistic computed (attested; results pushed {kanto_res_ts}, 4 min 23 s later).",
            f"Saved GitHub push record; plan sha256 \\texttt{{{kanto_s1['plan_sha256'][:12]}}}.",
        ),
        (
            "Kanto records only",
            f"\\texttt{{{kanto_s78['plan_commit'][:7]}}} / {_fmt_utc(kanto_s78['push_of_freezing_commit']['timestamp'])}",
            "Out-of-fold predictions fixed without reading confirmation outcomes (author attestation).",
            f"Saved GitHub push record; plan sha256 \\texttt{{{kanto_s78['plan_sha256'][:12]}}}.",
        ),
        (
            "FY2024 forecast deposits (three stages)",
            f"\\texttt{{9d0d486}}, \\texttt{{1795782}}, \\texttt{{f7c4d39}} / {_fmt_utc(reg_pushes['9d0d486'])}, {_fmt_utc(reg_pushes['1795782'])}, {_fmt_utc(reg_pushes['f7c4d39'])}",
            f"FY2024 reports already public on xROAD (blind to authors only); 150 Chubu bridges existed unopened on a lab drive; first FY2024 PDF requested {first_pdf24} (59 s after third push, for Kanto parser check).",
            "Saved GitHub push events; forecast sha256s \\texttt{7781ff1446f1}, \\texttt{d849b2479456}, \\texttt{1d21729880fa}.",
        ),
        (
            "National FY2024 photograph audit",
            f"\\texttt{{{nat_frozen['record_commit'][:7]}}} / {_fmt_utc(nat_frozen['push_of_freezing_commit']['timestamp'])} (amended \\texttt{{{nat_amend['record_commit'][:7]}}}, {_fmt_utc(nat_amend['push_of_freezing_commit']['timestamp'])})",
            "FY2024 PDFs being downloaded to score forecasts; no photograph page read and no national rater answer existed (attested).",
            f"Frozen record \\texttt{{final.json}} sha256 \\texttt{{{nat_frozen['record_sha256'][:12]}}} (amended \\texttt{{{nat_amend['record_sha256'][:12]}}}).",
        ),
        (
            "Chubu database replication",
            f"\\texttt{{{chubu['record_commit'][:7]}}} / {_fmt_utc(chubu['push_of_freezing_commit']['timestamp'])}",
            "Database counts of recorded change by type read; 28 near-duplicate training photos excluded; zero Chubu rater answers existed.",
            f"Frozen record \\texttt{{final.json}} sha256 \\texttt{{{chubu['record_sha256'][:12]}}}; answer sha256 committed before audit.",
        ),
        (
            "FY2025 confirmation cohort (plan)",
            f"\\texttt{{{fy25['record_commit'][:7]}}} / {_fmt_utc(fy25['push_of_freezing_commit']['timestamp'])}",
            f"Only FY2020/FY2025 bridge lists requested; zero FY2025 PDFs downloaded (first PDF request {first_pdf25}, 93 s after push); zero pairs or rater answers.",
            f"GitHub push precedes first PDF request; OpenTimestamps submitted 2026-12-01 15:02 UTC, anchored in Bitcoin blocks 978352--978353 (proof upgraded 2026-12-01 17:33 UTC) before any pair existed; \\texttt{{final.json}} sha256 \\texttt{{{fy25['record_sha256'][:12]}}}.",
        ),
        (
            "FY2025 addenda (bulk sites; photo sides)",
            f"\\texttt{{{fy25_b['record_commit'][:7]}}} / {_fmt_utc(fy25_b['push_of_freezing_commit']['timestamp'])}; \\texttt{{{fy25_s['record_commit'][:7]}}} / {_fmt_utc(fy25_s['push_of_freezing_commit']['timestamp'])}",
            "Structural check on first 81 bridges extracted to disk without inspecting grades (attested); zero damage pairs or rater answers.",
            f"OpenTimestamps submitted 2026-12-01 15:02 and 16:05 UTC, anchored in Bitcoin blocks 978352--978353 (bulk) and 978352 (sides; proofs upgraded 17:18--17:33 UTC); \\texttt{{final.json}} sha256s \\texttt{{{fy25_b['record_sha256'][:12]}}}, \\texttt{{{fy25_s['record_sha256'][:12]}}}.",
        ),
        (
            "FY2025 pre-written outcome text \\& answer hashes",
            f"\\texttt{{d0fec66}} / {_fmt_utc(conf_pushes['d0fec66'])}; \\texttt{{efd2698}} / {_fmt_utc(conf_pushes['efd2698'])}",
            "Outcome prose fixed 3 days before answer hashes were sealed; audit script executed once after \\texttt{efd2698}.",
            "Saved GitHub push records; text sha256 \\texttt{ab5494f23759}, answer-manifest sha256 \\texttt{d835bd791a8e}.",
        ),
        (
            "FY2026 blind forecast deposit (2,463 bridges)",
            "\\texttt{bcdb9d4} / 2026-12-04 04:02:14",
            "Unpublished FY2026 outcomes (blind to authors and public); xROAD FY2026 list counted 0 bridges at 03:46:09 UTC before build and at 04:02:28 UTC after push (FY2025 control list: 8,542).",
            f"GitHub push + OpenTimestamps of \\texttt{{manifest.json}} (sha256 \\texttt{{{v1_manifest_sha[:12]}}}, submitted 04:02 UTC, Bitcoin block 978706 at 06:07 UTC), pinning \\texttt{{registry.jsonl.gz}} (sha256 \\texttt{{{v1_forecast_sha[:12]}}}).",
        ),
    ]

    lines = [
        "% written by scripts/table_si_prereg.py from committed push-activity, request-log and timestamp records",
        r"\begin{sidewaystable}[p]",
        r"\singlespacing",
        r"\centering",
        r"\caption{\textbf{Pre-registration audit trail, data state at freeze, and third-party timestamps.} "
        r"All times are UTC. GitHub push timestamps were captured from GitHub's repository activity and events APIs while the repository was private; they become directly checkable alongside the commit history when the repository is made public, whereas OpenTimestamps (\texttt{.ots}) proofs are independently verifiable immediately against Bitcoin block headers with \texttt{ots verify}.}",
        r"\label{tab:si_prereg}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{>{\raggedright\arraybackslash}p{0.18\linewidth} >{\raggedright\arraybackslash}p{0.19\linewidth} >{\raggedright\arraybackslash}p{0.34\linewidth} >{\raggedright\arraybackslash}p{0.24\linewidth}}",
        r"\toprule",
        r"Analysis or deposit & Freeze commit / GitHub push (UTC) & State of data and answers at freeze & Verification record and hashes \\",
        r"\midrule",
    ]
    for name, commit_push, state, verif in rows:
        lines.append(f"{name} & {commit_push} & {state} & {verif} \\\\")
        lines.append(r"\addlinespace[2pt]")
    lines[-1] = r"\bottomrule"
    lines.extend(
        [
            r"\end{tabular}",
            r"\vspace{4pt}",
            r"{\scriptsize\raggedright\par",
            r"Full 64-character sha256 digests verified directly by \texttt{.ots} proofs: "
            r"FY2025 plan \texttt{final.json}, \texttt{" + fy25["record_sha256"] + r"}; "
            r"FY2025 bulk addendum \texttt{final.json}, \texttt{" + fy25_b["record_sha256"] + r"}; "
            r"FY2025 sides addendum \texttt{final.json}, \texttt{" + fy25_s["record_sha256"] + r"}; "
            r"FY2026 deposit \texttt{manifest.json}, \texttt{" + v1_manifest_sha + r"} "
            r"(which pins \texttt{registry.jsonl.gz}, sha256 \texttt{" + v1_forecast_sha + r"}).\par}",
            r"\end{sidewaystable}",
            "",
        ]
    )

    out = HERE / "figures" / "si_table_prereg.tex"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
