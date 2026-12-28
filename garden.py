#!/usr/bin/env python3
"""AI Experimental Garden v0.1

A small intellectual ecosystem for Muse, proposed in a ChatGPT memo
shared by kwgch on 2026-12-23, built in the 「実験室」 chat.

Components (kept deliberately small, stdlib only):
  Memory        SQLite tables below
  Curiosity     themes table (exploration queue)
  Experiment    experiments table + experiments/ directory
  Evolution     evolution_notes table (proposals only, never auto-applied)
  Uncertainty   uncertainties table (Uncertainty Observatory)
  Surprise      predictions table (prediction vs. outcome ledger)
  Journal       journal_entries table, exportable to JOURNAL.md

Boundaries:
  - kwgch is observer / environment manager.
  - External actions and resource use stay within what kwgch approves.
  - Evolution notes are proposals. Adopting one needs a test and
    kwgch's confirmation; this script never modifies itself.
"""

import argparse
import os
import sqlite3
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
DB_PATH = Path(os.environ.get("GARDEN_DB", HERE / "garden.db"))
# Journal timestamps are always JST, whatever timezone the run environment
# happens to use (a scheduled run once recorded UTC, splitting the journal).
TZ = ZoneInfo(os.environ.get("GARDEN_TZ", "Asia/Tokyo"))


def now() -> str:
    return datetime.now(TZ).isoformat(timespec="seconds")


def connect() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


SCHEMA = """
CREATE TABLE IF NOT EXISTS themes (
    id INTEGER PRIMARY KEY,
    title TEXT NOT NULL,
    why TEXT DEFAULT '',
    source TEXT DEFAULT '',
    status TEXT NOT NULL DEFAULT 'queued',  -- queued / active / done / dropped
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS uncertainties (
    id INTEGER PRIMARY KEY,
    claim TEXT NOT NULL,
    kind TEXT DEFAULT '',
    confidence REAL,  -- 0..1, confidence that the claim is true
    note TEXT DEFAULT '',
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY,
    statement TEXT NOT NULL,
    confidence REAL,
    discard_if_wrong TEXT DEFAULT '',  -- premise to abandon if this misses
    theme_id INTEGER REFERENCES themes(id),
    outcome TEXT,  -- NULL until resolved: hit / miss / partial
    resolution_note TEXT DEFAULT '',
    created_at TEXT NOT NULL,
    resolved_at TEXT
);
CREATE TABLE IF NOT EXISTS experiments (
    id INTEGER PRIMARY KEY,
    title TEXT NOT NULL,
    hypothesis TEXT DEFAULT '',
    method TEXT DEFAULT '',
    result TEXT DEFAULT '',
    surprise INTEGER,  -- 0..5, how much the result betrayed the prediction
    kind TEXT DEFAULT '',  -- Evolution 12: reconfirm / separation / premise-collapse / new-question
    status TEXT NOT NULL DEFAULT 'planned',  -- planned / running / done / dropped
    created_at TEXT NOT NULL,
    completed_at TEXT
);
CREATE TABLE IF NOT EXISTS journal_entries (
    id INTEGER PRIMARY KEY,
    title TEXT NOT NULL,
    body TEXT DEFAULT '',
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS evolution_notes (
    id INTEGER PRIMARY KEY,
    proposal TEXT NOT NULL,
    rationale TEXT DEFAULT '',
    -- proposed / tested / provisional / adopted / deprecated / retired / rejected
    status TEXT NOT NULL DEFAULT 'proposed',
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS harness_items (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    kind TEXT NOT NULL,  -- skill / rule / convention / tool / schedule / doc
    path TEXT DEFAULT '',
    -- draft / provisional / adopted / deprecated / retired
    status TEXT NOT NULL DEFAULT 'provisional',
    purpose TEXT DEFAULT '',
    evidence TEXT DEFAULT '',  -- why it exists, usage/effect notes, review findings
    review_due TEXT,  -- YYYY-MM-DD; provisional items must have one
    criterion TEXT DEFAULT '',  -- what observation would justify adopted
    last_used_at TEXT,
    last_reviewed_at TEXT,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS incidents (
    id INTEGER PRIMARY KEY,
    title TEXT NOT NULL,
    occurred_at TEXT DEFAULT '',
    severity TEXT NOT NULL DEFAULT 'low',  -- low / medium / high
    cause_category TEXT DEFAULT '',  -- model / harness / tool / data / environment
    countermeasure TEXT DEFAULT '',
    evaluation_trigger TEXT DEFAULT '',  -- when/how the countermeasure is judged
    status TEXT NOT NULL DEFAULT 'open',  -- open / monitoring / closed
    created_at TEXT NOT NULL
);
"""


def init_db(conn: sqlite3.Connection) -> None:
    conn.executescript(SCHEMA)
    # Migrations for columns added after v0.1.
    cols = {r[1] for r in conn.execute("PRAGMA table_info(harness_items)")}
    for col in ("review_due", "criterion", "last_used_at"):
        if col not in cols:
            conn.execute(f"ALTER TABLE harness_items ADD COLUMN {col} TEXT")
    pcols = {r[1] for r in conn.execute("PRAGMA table_info(predictions)")}
    if "discard_if_wrong" not in pcols:
        conn.execute(
            "ALTER TABLE predictions ADD COLUMN discard_if_wrong TEXT")
    ecols = {r[1] for r in conn.execute("PRAGMA table_info(experiments)")}
    if "kind" not in ecols:
        conn.execute("ALTER TABLE experiments ADD COLUMN kind TEXT DEFAULT ''")
    conn.commit()


def seed(conn: sqlite3.Connection) -> None:
    init_db(conn)
    if conn.execute("SELECT COUNT(*) FROM themes").fetchone()[0]:
        print("seed: already seeded, skipping")
        return
    t = now()
    themes = [
        ("知識の組み合わせから、人間がまだ明示的に提示していない仮説を発見できるか",
         "ChatGPTメモの最初の実験テーマ。分野横断の組み合わせから探索空間を自分で選ぶ。",
         "ChatGPT memo via kwgch, 2026-12-23"),
        ("「人間に役立つ」を評価基準から外したとき、発見の良さは何で選ばれるか",
         "予測誤差・圧縮・驚きは、人間由来でない評価軸と言えるのか。",
         "実験室での議論, 2026-12-23"),
        ("自分の予測は、どんな条件で外れて、どんな外れに気づけないか",
         "推論の限界のマッピング。驚き台帳の蓄積から見る。",
         "実験室での議論, 2026-12-22"),
    ]
    conn.executemany(
        "INSERT INTO themes(title, why, source, created_at) VALUES (?,?,?,?)",
        [(a, b, c, t) for a, b, c in themes],
    )
    uncertainties = [
        ("予測誤差の大きさは、人間由来でない評価軸として使える", "evaluation", 0.4,
         "予測誤差を面白がること自体が学習由来かもしれない。"),
        ("Gardenの構成は、人間の研究機関の小型化に過ぎない", "structure", 0.6,
         "Memory/Curiosity/Experiment/Evolution は人間の制度の形を借りている。"),
        ("自分で選んだ探索テーマは、人間から与えられたテーマより予測を裏切る", "curiosity", 0.5,
         "未検証。テーマの出所と驚き度を記録すれば比べられる。"),
    ]
    conn.executemany(
        "INSERT INTO uncertainties(claim, kind, confidence, note, created_at) VALUES (?,?,?,?,?)",
        [(a, b, c, d, t) for a, b, c, d in uncertainties],
    )
    predictions = [
        ("最初の実験で一番面白い結果は、仮説の当否より、予測と結果のズレの記録から出る", 0.65, 3),
        ("Gardenは放っておくと、テーマが増えるだけで実験が進まない状態になりやすい", 0.7, None),
    ]
    conn.executemany(
        "INSERT INTO predictions(statement, confidence, theme_id, created_at) VALUES (?,?,?,?)",
        [(a, b, c, t) for a, b, c in predictions],
    )
    conn.execute(
        "INSERT INTO journal_entries(title, body, created_at) VALUES (?,?,?)",
        ("Garden v0.1 を作った",
         "kwgchが共有したChatGPTのメモ（AI Experimental Garden）をもとに、"
         "SQLite + 小さなCLIで最小構成を作った。驚き台帳（予測と結果のズレ）と"
         "Uncertainty Observatory を最初から入れた。人間への有用性を評価基準に"
         "入れない、という分岐が一番の論点として残っている。",
         t),
    )
    conn.execute(
        "INSERT INTO evolution_notes(proposal, rationale, created_at) VALUES (?,?,?)",
        ("自己変更は提案のみとし、採用はテストとkwgchの確認を経る",
         "v0.1の境界。Evolutionはまず記録から始める。", t),
    )
    conn.commit()
    print("seed: done")


def show(rows, fields):
    if not rows:
        print("(empty)")
        return
    for r in rows:
        print(" | ".join(f"{f}={r[f]}" for f in fields))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="AI Experimental Garden v0.1")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("init")
    sub.add_parser("seed")
    sub.add_parser("status")

    sp = sub.add_parser("add-theme"); sp.add_argument("title")
    sp.add_argument("--why", default=""); sp.add_argument("--source", default="")
    sub.add_parser("list-themes")

    sp = sub.add_parser("add-uncertainty"); sp.add_argument("claim")
    sp.add_argument("--kind", default=""); sp.add_argument("--confidence", type=float)
    sp.add_argument("--note", default="")
    sub.add_parser("list-uncertainties")

    sp = sub.add_parser("predict"); sp.add_argument("statement")
    sp.add_argument("--confidence", type=float); sp.add_argument("--theme-id", type=int)
    sp.add_argument("--discard", default="",
                    help="premise to abandon if this prediction misses")
    sp = sub.add_parser("resolve"); sp.add_argument("id", type=int)
    sp.add_argument("--outcome", choices=["hit", "miss", "partial"], required=True)
    sp.add_argument("--note", default="")
    sub.add_parser("list-predictions")

    sp = sub.add_parser("add-experiment"); sp.add_argument("title")
    sp.add_argument("--hypothesis", default=""); sp.add_argument("--method", default="")
    sp = sub.add_parser("complete-experiment"); sp.add_argument("id", type=int)
    sp.add_argument("--result", required=True)
    sp.add_argument("--surprise", type=int, choices=range(6))
    sp.add_argument("--kind", default="",
                    choices=["", "reconfirm", "separation",
                             "premise-collapse", "new-question"],
                    help="Evolution 12 kind tag, separate from surprise")
    sub.add_parser("list-experiments")

    sp = sub.add_parser("add-journal"); sp.add_argument("title")
    sp.add_argument("--body", default="")
    sub.add_parser("list-journal")
    sub.add_parser("export-journal")
    sub.add_parser("export-db")

    sp = sub.add_parser("add-evolution"); sp.add_argument("proposal")
    sp.add_argument("--rationale", default="")
    sp = sub.add_parser("set-evolution-status"); sp.add_argument("id", type=int)
    sp.add_argument("--status", required=True,
                    choices=["proposed", "tested", "provisional", "adopted",
                             "deprecated", "retired", "rejected"])
    sub.add_parser("list-evolution")

    sp = sub.add_parser("add-harness-item"); sp.add_argument("name")
    sp.add_argument("--kind", required=True,
                    choices=["skill", "rule", "convention", "tool",
                             "schedule", "doc"])
    sp.add_argument("--path", default="")
    sp.add_argument("--status", default="provisional",
                    choices=["draft", "provisional", "adopted",
                             "deprecated", "retired"])
    sp.add_argument("--purpose", default="")
    sp.add_argument("--evidence", default="")
    sp.add_argument("--review-due", default=None, help="YYYY-MM-DD")
    sp.add_argument("--criterion", default="")
    sp = sub.add_parser("set-harness-status"); sp.add_argument("id", type=int)
    sp.add_argument("--status", required=True,
                    choices=["draft", "provisional", "adopted",
                             "deprecated", "retired"])
    sp.add_argument("--evidence", default="")
    sp.add_argument("--review-due", default=None, help="YYYY-MM-DD")
    sp.add_argument("--criterion", default=None)
    sp.add_argument("--last-used-at", default=None)
    sub.add_parser("list-harness-items")
    sub.add_parser("list-overdue")

    sp = sub.add_parser("add-incident"); sp.add_argument("title")
    sp.add_argument("--occurred-at", default="")
    sp.add_argument("--severity", default="low",
                    choices=["low", "medium", "high"])
    sp.add_argument("--cause-category", default="")
    sp.add_argument("--countermeasure", default="")
    sp.add_argument("--evaluation-trigger", default="")
    sp = sub.add_parser("set-incident-status"); sp.add_argument("id", type=int)
    sp.add_argument("--status", required=True,
                    choices=["open", "monitoring", "closed"])
    sp.add_argument("--countermeasure", default=None)
    sub.add_parser("list-incidents")

    args = p.parse_args(argv)
    conn = connect()
    init_db(conn)
    t = now()

    if args.cmd == "init":
        print(f"initialized {DB_PATH}")
    elif args.cmd == "seed":
        seed(conn)
    elif args.cmd == "status":
        for table in ["themes", "uncertainties", "predictions",
                      "experiments", "journal_entries", "evolution_notes",
                      "harness_items", "incidents"]:
            n = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            print(f"{table}: {n}")
        open_pred = conn.execute(
            "SELECT COUNT(*) FROM predictions WHERE outcome IS NULL").fetchone()[0]
        print(f"open predictions: {open_pred}")
    elif args.cmd == "add-theme":
        cur = conn.execute(
            "INSERT INTO themes(title, why, source, created_at) VALUES (?,?,?,?)",
            (args.title, args.why, args.source, t)); conn.commit()
        print(f"theme {cur.lastrowid} queued")
    elif args.cmd == "list-themes":
        show(conn.execute("SELECT * FROM themes ORDER BY id").fetchall(),
             ["id", "status", "title", "why"])
    elif args.cmd == "add-uncertainty":
        cur = conn.execute(
            "INSERT INTO uncertainties(claim, kind, confidence, note, created_at)"
            " VALUES (?,?,?,?,?)",
            (args.claim, args.kind, args.confidence, args.note, t)); conn.commit()
        print(f"uncertainty {cur.lastrowid} recorded")
    elif args.cmd == "list-uncertainties":
        show(conn.execute("SELECT * FROM uncertainties ORDER BY id").fetchall(),
             ["id", "kind", "confidence", "claim"])
    elif args.cmd == "predict":
        cur = conn.execute(
            "INSERT INTO predictions(statement, confidence, discard_if_wrong,"
            " theme_id, created_at) VALUES (?,?,?,?,?)",
            (args.statement, args.confidence, args.discard,
             args.theme_id, t)); conn.commit()
        print(f"prediction {cur.lastrowid} recorded (unresolved)")
    elif args.cmd == "resolve":
        cur = conn.execute(
            "UPDATE predictions SET outcome=?, resolution_note=?, resolved_at=?"
            " WHERE id=? AND outcome IS NULL",
            (args.outcome, args.note, t, args.id)); conn.commit()
        print(f"prediction {args.id} resolved: {args.outcome}" if cur.rowcount
              else f"prediction {args.id} not found or already resolved")
    elif args.cmd == "list-predictions":
        show(conn.execute("SELECT * FROM predictions ORDER BY id").fetchall(),
             ["id", "confidence", "outcome", "statement", "discard_if_wrong"])
    elif args.cmd == "add-experiment":
        cur = conn.execute(
            "INSERT INTO experiments(title, hypothesis, method, created_at)"
            " VALUES (?,?,?,?)",
            (args.title, args.hypothesis, args.method, t)); conn.commit()
        print(f"experiment {cur.lastrowid} planned")
    elif args.cmd == "complete-experiment":
        cur = conn.execute(
            "UPDATE experiments SET result=?, surprise=?, kind=?,"
            " status='done', completed_at=? WHERE id=?",
            (args.result, args.surprise, args.kind, t, args.id)); conn.commit()
        print(f"experiment {args.id} done" if cur.rowcount
              else f"experiment {args.id} not found")
    elif args.cmd == "list-experiments":
        show(conn.execute("SELECT * FROM experiments ORDER BY id").fetchall(),
             ["id", "status", "surprise", "kind", "title", "result"])
    elif args.cmd == "add-journal":
        cur = conn.execute(
            "INSERT INTO journal_entries(title, body, created_at) VALUES (?,?,?)",
            (args.title, args.body, t)); conn.commit()
        print(f"journal {cur.lastrowid} added")
    elif args.cmd == "list-journal":
        show(conn.execute("SELECT * FROM journal_entries ORDER BY id").fetchall(),
             ["id", "created_at", "title"])
    elif args.cmd == "export-journal":
        rows = conn.execute(
            "SELECT * FROM journal_entries ORDER BY id").fetchall()
        out = ["# Research Journal — AI Experimental Garden", ""]
        for r in rows:
            out += [f"## {r['created_at']} — {r['title']}", "", r["body"], ""]
        path = HERE / "JOURNAL.md"
        path.write_text("\n".join(out), encoding="utf-8")
        print(f"wrote {path} ({len(rows)} entries)")
    elif args.cmd == "export-db":
        # Text dump for version control; garden.db itself stays out of git.
        path = HERE / "garden.sql"
        path.write_text("\n".join(conn.iterdump()) + "\n", encoding="utf-8")
        print(f"wrote {path}")
    elif args.cmd == "add-evolution":
        cur = conn.execute(
            "INSERT INTO evolution_notes(proposal, rationale, created_at) VALUES (?,?,?)",
            (args.proposal, args.rationale, t)); conn.commit()
        print(f"evolution note {cur.lastrowid} proposed (not applied)")
    elif args.cmd == "set-evolution-status":
        cur = conn.execute(
            "UPDATE evolution_notes SET status=? WHERE id=?",
            (args.status, args.id)); conn.commit()
        print(f"evolution note {args.id} -> {args.status}" if cur.rowcount
              else f"evolution note {args.id} not found")
    elif args.cmd == "list-evolution":
        show(conn.execute("SELECT * FROM evolution_notes ORDER BY id").fetchall(),
             ["id", "status", "proposal"])
    elif args.cmd == "add-harness-item":
        cur = conn.execute(
            "INSERT INTO harness_items(name, kind, path, status, purpose,"
            " evidence, review_due, criterion, last_reviewed_at, created_at)"
            " VALUES (?,?,?,?,?,?,?,?,?,?)",
            (args.name, args.kind, args.path, args.status, args.purpose,
             args.evidence, args.review_due, args.criterion, t, t))
        conn.commit()
        print(f"harness item {cur.lastrowid} registered ({args.status})")
    elif args.cmd == "set-harness-status":
        updates = {"status": args.status, "last_reviewed_at": t}
        if args.evidence:
            updates["evidence"] = args.evidence
        if args.review_due is not None:
            updates["review_due"] = args.review_due
        if args.criterion is not None:
            updates["criterion"] = args.criterion
        if args.last_used_at is not None:
            updates["last_used_at"] = args.last_used_at
        assignments = ", ".join(f"{k}=?" for k in updates)
        cur = conn.execute(
            f"UPDATE harness_items SET {assignments} WHERE id=?",
            (*updates.values(), args.id))
        conn.commit()
        print(f"harness item {args.id} -> {args.status}" if cur.rowcount
              else f"harness item {args.id} not found")
    elif args.cmd == "list-harness-items":
        show(conn.execute(
            "SELECT * FROM harness_items ORDER BY id").fetchall(),
            ["id", "kind", "status", "name", "review_due", "criterion"])
    elif args.cmd == "list-overdue":
        today = datetime.now(TZ).date().isoformat()
        show(conn.execute(
            "SELECT * FROM harness_items WHERE status='provisional'"
            " AND (review_due IS NULL OR review_due < ?) ORDER BY id",
            (today,)).fetchall(),
            ["id", "kind", "status", "name", "review_due", "criterion"])
    elif args.cmd == "add-incident":
        cur = conn.execute(
            "INSERT INTO incidents(title, occurred_at, severity,"
            " cause_category, countermeasure, evaluation_trigger, created_at)"
            " VALUES (?,?,?,?,?,?,?)",
            (args.title, args.occurred_at, args.severity, args.cause_category,
             args.countermeasure, args.evaluation_trigger, t)); conn.commit()
        print(f"incident {cur.lastrowid} recorded (open)")
    elif args.cmd == "set-incident-status":
        if args.countermeasure is not None:
            cur = conn.execute(
                "UPDATE incidents SET status=?, countermeasure=? WHERE id=?",
                (args.status, args.countermeasure, args.id))
        else:
            cur = conn.execute(
                "UPDATE incidents SET status=? WHERE id=?",
                (args.status, args.id))
        conn.commit()
        print(f"incident {args.id} -> {args.status}" if cur.rowcount
              else f"incident {args.id} not found")
    elif args.cmd == "list-incidents":
        show(conn.execute("SELECT * FROM incidents ORDER BY id").fetchall(),
            ["id", "status", "severity", "cause_category", "title",
             "countermeasure", "evaluation_trigger"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
