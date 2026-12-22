r"""The national forecast registry v1 (FY2026, blind): FY2021 records of bridges inspected in FY2021.

The registry's v0 and v0.1 forecast FY2024 from FY2019 records; FY2024 was public by the time they
were scored, so they are blind only to us. v1 forecasts FY2026 (most bridges inspected in FY2021
are due again in FY2026, the five-year cycle) before xROAD lists FY2026 at all. This pulls its
inputs: bridges of the nine bureaus outside Kanto inspected in FY2021, in salted order (salt
``national-registry-v1``), up to ``--per-area`` per bureau, leaving out the earlier deposits' and
the reconnaissance's bridges; for each, the FY2021 forms 0, 11 and 12 (cached, paced, at most
``--cap`` requests a day for all runs; ``--until-done`` waits for the next day at the cap).

Every run first asks, past the cache, how many facilities the FY2026 list holds, and asks the same
of two control years: FY2025, whose list holds facilities (an empty or unreadable answer there
means the endpoint is not answering what we ask, so the check fails), and FY2030, which cannot have
reports (recorded only, readable or not). Each reply is kept, before it is read, in
``list_checks/<year>_<time>_<status>_<sha256[:12]>.json``; the report
records the FY2026 count (``target_list_count``), the replies (``list_check_replies``), the time
(``target_list_checked_at``) and the sha256 of the code that asked. The list is open
(``target_list_open``) when it holds at least one facility: the endpoint took FY2026 with an empty
list on 2026-12-03, so taking the year says nothing (pre-registration change log, 2026-12-04; until
then the check was ``year_open``, which stopped the run). A run that finds the list open fetches
nothing and a failed check stops the run. ``--check-only`` asks again (three requests) right before
the build: it appends a failure to ``target_list_check_errors`` and never clears ``stopped``, and
an open list sets ``stopped`` for good. ``cgm_ml.eval.registry_elements build`` re-reads every kept
FY2026 reply and refuses if any lists a facility or cannot be read, if the last check is older than
72 hours or its FY2025 control is empty, or if any chosen form lacks a final answer.
``--check-after-deposit`` asks once more after the deposit is stamped and pushed, without touching
the report (its kept replies are committed with the deposit: a list that has listed a facility does
not go back to empty). Writes ``data/xroad/registry/sample_v1.json`` (facility IDs and status per
form; on the NAS).

Usage (onprem_k8s):
  render_jobs.py script --node cpu_node_2 --root national/repo --xroad-secret xroad-api \
      -- scripts/s_20261130_xroad_registry_v1_fetch.py --per-area 300 --cap 100000 --until-done
"""

import argparse
import hashlib
import json
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from gateways.xroad import client as client_module
from gateways.xroad import list_check as list_check_module
from gateways.xroad.client import (
    JST,
    Op,
    Pacing,
    Query,
    XroadClient,
    XroadError,
    XroadQuotaError,
    load_api_key,
)
from gateways.xroad.list_check import ask_list, parse_list_reply
from s_20261122_xroad_registry_fetch import _fetch, deposited_bridges, recon_bridges

REPO_ROOT = Path(__file__).resolve().parents[5]
CACHE = REPO_ROOT / "data/xroad/cache"
OUT = REPO_ROOT / "data/xroad/registry"
REGISTRY = REPO_ROOT / "data/derived/inspection_vlm/v1/registry"
DEPOSITS = ("v0", "v0.1", "v0.1b")
AREAS = ("北海道", "東北", "北陸", "中部", "近畿", "中国", "四国", "九州", "沖縄")
EARLIER, TARGET = 2021, 2026
CONTROL_LISTED, CONTROL_FUTURE = 2025, 2030  # a year that lists facilities; one that cannot
FORMS = (0, 11, 12)
SALT = "national-registry-v1"


def order(ids: list[str]) -> list[str]:
    return sorted(ids, key=lambda f: hashlib.sha256(f"{SALT}|{f}".encode()).hexdigest())


def choose(client: XroadClient, per_area: int) -> dict[str, list[str]]:
    """Bureau -> the chosen facility IDs (the FY2021 list in salted order, earlier deposits out)."""
    registries = [REGISTRY / d / "registry.jsonl.gz" for d in DEPOSITS]
    taken = {f for area in deposited_bridges(registries).values() for f in area}
    recon = recon_bridges()
    out = {}
    for area in AREAS:
        listed = client.bridges(EARLIER, [Query("area_value", area, Op.CONTAINS)])
        kept = [f for f in order(sorted(set(listed))) if f not in taken
                and hashlib.sha256(f.encode()).hexdigest()[:16] not in recon]  # fmt: skip
        out[area] = kept[:per_area]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--per-area", type=int, default=300)  # section 6.1 (2026-12-02)
    parser.add_argument("--cap", type=int, default=500, help="network requests per day (all runs)")
    parser.add_argument("--until-done", action="store_true")
    parser.add_argument("--check-only", action="store_true",
                        help="only count the FY2026 list (and its two controls) and record it in "
                             "the report (three requests; run right before the deposit is built)")  # fmt: skip
    parser.add_argument("--check-after-deposit", action="store_true",
                        help="count the FY2026 list once more after the deposit is pushed; keep the "
                             "replies, leave the report alone (three requests)")  # fmt: skip
    args = parser.parse_args()
    if args.check_only:
        check_only()
    elif args.check_after_deposit:
        check_after_deposit()
    else:
        fetch(args)


def fetch(args: argparse.Namespace) -> None:
    """Check the FY2026 list, then pull the chosen bridges' FY2021 forms (module docstring)."""
    client = XroadClient(load_api_key(), CACHE, Pacing(min_interval=1.0, daily_cap=args.cap))
    report: dict[str, Any] = {"run_at": datetime.now(UTC).isoformat(timespec="seconds"),
                              "registry": "v1", "earlier_year": EARLIER, "target_year": TARGET,
                              "areas": {}, "stopped": None}  # fmt: skip
    started = time.time()
    while True:
        try:
            try:
                check_list(client, report)
            except XroadQuotaError:
                raise
            except Exception as error:  # any failure leaves the list unknown
                report["target_list_open"] = None
                report.setdefault("target_list_check_errors", []).append(_failure(error))
                report["stopped"] = f"the FY{TARGET} list check failed: {error!r}"
                break
            if report["target_list_open"]:
                report["stopped"] = (f"the FY{TARGET} list holds {report['target_list_count']} "
                                     "facilities: no blind deposit can be made")  # fmt: skip
                break
            for area, chosen in choose(client, args.per_area).items():
                status = report["areas"].setdefault(area, {"chosen": chosen, "status": {}})[
                    "status"
                ]
                for fid in chosen:
                    status[fid] = {str(f): _fetch(client, EARLIER, fid, f) for f in FORMS}
            report["stopped"] = None
            break
        except XroadQuotaError as error:
            report["stopped"] = str(error)
            if not args.until_done:
                break
            _write(report, client, started)
            wait = max(0.0, error.resume_at - time.time()) + 60
            print(f"{datetime.now(JST).isoformat(timespec='minutes')} {error}; "
                  f"waiting {wait / 3600:.1f} h", flush=True)  # fmt: skip
            time.sleep(wait)
    _write(report, client, started)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class ListCheckFailedError(RuntimeError):
    """A list check whose FY2026 reply or FY2025 control could not be counted.

    ``replies`` names the kept files of the failed check.
    """

    def __init__(self, message: str, replies: dict[str, dict[str, Any]]) -> None:
        super().__init__(message)
        self.replies = replies


def check_list(client: XroadClient, report: dict[str, Any]) -> None:
    """Count the FY2026 list and its two control lists past the cache; keep the replies; record.

    Three requests. Every reply is written to ``list_checks/<year>_<time>_<status>_<sha12>.json``
    before it is read. The FY2026 reply and the FY2025 control are read strictly; an unreadable
    one, or an empty control, raises ``ListCheckFailedError``. FY2030 is recorded only (its count,
    or None when it cannot be read).
    """
    now = datetime.now(UTC)
    folder = OUT / "list_checks"
    folder.mkdir(parents=True, exist_ok=True)
    kept: dict[str, dict[str, Any]] = {}
    for year in (TARGET, CONTROL_LISTED, CONTROL_FUTURE):
        try:
            status, body = ask_list(client, year)
        except XroadError as error:  # no answer, or a status the client does not return
            kept[str(year)] = {"file": None, "status": error.status, "sha256": None, "count": None,
                               "error": str(error)[:300]}  # fmt: skip
            if year == CONTROL_FUTURE:  # recorded only
                continue
            msg = f"the FY{year} list request failed: {error}"
            raise ListCheckFailedError(msg, kept) from error
        digest = hashlib.sha256(body).hexdigest()
        name = f"{year}_{now:%Y%m%dT%H%M%SZ}_{status}_{digest[:12]}.json"
        (folder / name).write_bytes(body)
        try:
            count: int | None = parse_list_reply(status, body, year).count
        except XroadError:
            count = None
        kept[str(year)] = {"file": name, "status": status, "sha256": digest, "count": count}
    if kept[str(TARGET)]["count"] is None:
        msg = f"the FY{TARGET} list reply cannot be read (kept as {kept[str(TARGET)]['file']})"
        raise ListCheckFailedError(msg, kept)
    if not kept[str(CONTROL_LISTED)]["count"]:
        msg = f"the FY{CONTROL_LISTED} control list is empty or unreadable: the endpoint cannot be read"
        raise ListCheckFailedError(msg, kept)
    target = kept[str(TARGET)]
    report.update(target_list_open=target["count"] > 0, target_list_count=target["count"],
                  target_list_reply_sha256=target["sha256"],
                  target_list_checked_at=now.isoformat(timespec="seconds"),
                  list_check_replies=kept,
                  list_check_code_sha256={"fetch_script": _sha256(Path(__file__)),
                                          "list_check": _sha256(Path(list_check_module.__file__)),
                                          "xroad_client": _sha256(Path(client_module.__file__))})  # fmt: skip


def _failure(error: Exception) -> dict[str, Any]:
    return {"at": datetime.now(UTC).isoformat(timespec="seconds"), "error": repr(error),
            "replies": getattr(error, "replies", None)}  # fmt: skip


def check_only() -> None:
    """Count the FY2026 list once more (with its controls) and record it in the last fetch's report.

    ``build`` refuses a check older than 72 hours. A failure is appended to
    ``target_list_check_errors`` (kept for good) and leaves the list unknown until a later check
    succeeds; ``stopped`` is never cleared here, and a list that holds a facility sets it.
    """
    path = OUT / "sample_v1.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    # paced as every other request, but outside any day's cap: the check must run right before
    # the build whatever the day's count
    client = XroadClient(load_api_key(), CACHE, Pacing(min_interval=1.0, daily_cap=None))
    try:
        check_list(client, report)
    except Exception as error:  # any failure leaves the list unknown
        report["target_list_open"] = report["target_list_count"] = None
        report.setdefault("target_list_check_errors", []).append(_failure(error))
    else:
        if report["target_list_open"]:
            report["stopped"] = (f"the FY{TARGET} list held {report['target_list_count']} "
                                 f"facilities at {report['target_list_checked_at']}: no blind "
                                 "deposit can be made")  # fmt: skip
    path.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print({k: report.get(k) for k in ("target_list_open", "target_list_count", "target_list_checked_at",
                                      "list_check_replies", "stopped")},
          "errors so far:", len(report.get("target_list_check_errors", [])), flush=True)  # fmt: skip


def check_after_deposit() -> None:
    """Count the FY2026 list once more after the deposit is stamped and pushed.

    The report is left alone; the replies are kept like every check's. Exits non-zero when the
    list holds a facility or the check fails (the runbook then asks again until one succeeds).
    """
    client = XroadClient(load_api_key(), CACHE, Pacing(min_interval=1.0, daily_cap=None))
    report: dict[str, Any] = {}
    try:
        check_list(client, report)
    except Exception as error:
        print(_failure(error), flush=True)
        msg = f"the check failed: {error!r}"
        raise SystemExit(msg) from None
    print({k: report[k] for k in ("target_list_open", "target_list_count", "target_list_checked_at",
                                  "list_check_replies")}, flush=True)  # fmt: skip
    if report["target_list_open"]:
        msg = f"the FY{TARGET} list now holds {report['target_list_count']} facilities"
        raise SystemExit(msg)


def _write(report: dict[str, Any], client: XroadClient, started: float) -> None:
    report["requests"] = client.requests
    report["seconds"] = round(time.time() - started, 1)
    report["written_at"] = datetime.now(UTC).isoformat(timespec="seconds")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "sample_v1.json").write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n",
                                        encoding="utf-8")  # fmt: skip
    done = Counter(
        "complete" if all(v == "ok" for v in s.values()) else "incomplete"
        for a in report["areas"].values() for s in a["status"].values()
    )  # fmt: skip
    print({"requests": report["requests"], "target_list_open": report.get("target_list_open"),
           "stopped": report["stopped"], "bridges": dict(done)}, flush=True)  # fmt: skip


if __name__ == "__main__":
    main()
