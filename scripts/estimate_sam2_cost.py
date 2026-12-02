#!/usr/bin/env python3
"""Read-only SAM2 budgeting; no inference, labels, crop writes or database updates.

Default inputs are explicit LOCAL snapshots, not a claim of current production
state. stdout is JSON, or Markdown with --format markdown. A source can be
overridden with repeated --dataset NAME=CORPUS=DATABASE arguments. CORPUS must
identify the original game: test10 and LAL share it; MuPNIT games must not.
Use --audit-db ARM=DATABASE for the exact snapshots behind verdicts.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sqlite3
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORPUS = "20250501_LAL_MIN"
TIMES = (0.05, 0.1, 0.2)  # User-specified sensitivity assumptions, NOT benchmarks.
DATASETS = ("test10", "LAL-162", "OKC", "MuPNIT")
AUDIT_DIR = Path("var/l2-20261202/remote-task4")
DEFAULT_AUDIT = {
    "baseline": ROOT / AUDIT_DIR / "baseline/player-library.sqlite3",
    "l2g": ROOT / AUDIT_DIR / "l2g2/player-library.sqlite3",
}


def default_sources() -> list[tuple[str, str, Path]]:
    sources = [
        ("test10", CORPUS, DEFAULT_AUDIT["l2g"]),
        (
            "LAL-162",
            CORPUS,
            ROOT / "var/vit-triple-bench/lal_min_phase_a/player-library.sqlite3",
        ),
        (
            "OKC",
            "20250506_OKC_DEN",
            ROOT
            / "var/pl-nba-okc-den/run-20261126T091312Z/gallery-recovered/player-library.sqlite3",
        ),
    ]
    for game in ("0021600457", "0021800938", "0022100735", "0042100404", "0042200115"):
        path = ROOT / f"var/l2-20261201/recall-audit/frozen/games/{game}/player-library.sqlite3"
        sources.append(("MuPNIT", game, path))
    return sources


@contextmanager
def read_database(path: Path):
    path = path.resolve(strict=True)
    # immutable avoids creating WAL/SHM files. Reject sidecars so uncheckpointed
    # changes cannot silently disappear from this frozen-snapshot inventory.
    if Path(str(path) + "-wal").exists() or Path(str(path) + "-journal").exists():
        raise ValueError(f"not a frozen database (journal/WAL present): {path}")
    connection = sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)
    try:
        connection.execute("PRAGMA query_only=ON")
        yield connection
    finally:
        connection.close()


def fingerprint(path: Path) -> dict:
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"path": str(path.resolve()), "bytes": path.stat().st_size, "sha256": digest}


def observation_keys(segment: dict, corpus: str) -> set[tuple]:
    observations = segment["observations"]
    if segment["observation_count"] != len(observations):
        raise ValueError(f"observation_count mismatch: {segment['segment_id']}")
    # Person-frame jobs, not distinct video frames; source track IDs survive
    # stitch in observations. Never expand end_frame - start_frame over gaps.
    return {
        (
            corpus,
            str(obs.get("video_id", segment["video_id"])),
            int(obs.get("local_track_id", segment["local_track_id"])),
            int(obs["frame_idx"]),
        )
        for obs in observations
    }


def load_targets(verdicts: dict, audit_databases: dict[str, Path]) -> tuple[set, list[dict]]:
    targets: set[tuple] = set()
    summaries = []
    seen = set()
    wanted: dict[str, set[str]] = {}
    for row in verdicts["rows"]:
        key = (row["arm"], row["segment_id"])
        if key in seen:
            raise ValueError(f"duplicate verdict: {key}")
        seen.add(key)
        if row["verdict"] not in (None, "clean", "double_bbox", "identity_switch", "track_lost"):
            raise ValueError(f"invalid verdict: {key}")
        wanted.setdefault(row["arm"], set())
        if row["verdict"] == "double_bbox":
            wanted[row["arm"]].add(row["segment_id"])
    for arm, ids in sorted(wanted.items()):
        found = set()
        jobs = set()
        with read_database(audit_databases[arm]) as conn:
            for match, sid, payload in conn.execute(
                "SELECT match_id,segment_id,segment_json FROM dual_stream_segments"
            ):
                if sid not in ids:
                    continue
                if match != CORPUS or sid in found:
                    raise ValueError(f"ambiguous audit corpus/segment: {arm}/{sid}")
                found.add(sid)
                jobs.update(observation_keys(json.loads(payload), CORPUS))
            stale = stored_counts(conn, {(CORPUS, sid) for sid in found})
        if ids != found:
            raise ValueError(f"missing double_bbox segments: {arm}/{sorted(ids - found)}")
        targets.update(jobs)
        rated = sum(r["arm"] == arm and r["verdict"] is not None for r in verdicts["rows"])
        summaries.append(
            {
                "arm": arm,
                "rated": rated,
                "double_bbox": len(ids),
                "rate": len(ids) / rated if rated else None,
                "segment_ids": sorted(ids),
                "observation_frames": len(jobs),
                "stale": stale,
            }
        )
    return targets, summaries


def stored_counts(conn: sqlite3.Connection, selected: set[tuple[str, str]] | None) -> dict:
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    counts = Counter()
    for match, sid, shape, feature in conn.execute(
        "SELECT match_id,segment_id,shape_json,feature_json FROM dual_stream_segments"
    ):
        if selected is None or (match, sid) in selected:
            counts[f"appearance_{json.loads(shape)[0]}"] += 1
            counts["feature_payloads"] += 1
            counts["jersey_predictions"] += json.loads(feature).get("jersey") is not None
    for table, label in (
        ("prototypes", "prototypes"),
        ("dual_stream_decisions", "decisions"),
        ("dual_stream_segment_metadata", "metadata"),
    ):
        if table in tables:
            counts[label] = sum(
                selected is None or (m, s) in selected
                for m, s in conn.execute(f"SELECT match_id,segment_id FROM {table}")
            )
    result = dict(counts)
    for key in ("appearance_768", "appearance_512", "feature_payloads", "jersey_predictions"):
        result.setdefault(key, 0)
    result["segment_evidence_latest"] = None
    result["segment_evidence_history"] = None
    if "segment_evidence" in tables:
        latest = set()
        history = 0
        for m, s in conn.execute("SELECT match_id,segment_id FROM segment_evidence"):
            if selected is None or (m, s) in selected:
                latest.add((m, s))
                history += 1
        result["segment_evidence_latest"] = len(latest)
        result["segment_evidence_history"] = history
    return result


def inventory(path: Path, corpus: str, targets: set) -> dict:
    all_jobs = set()
    selected_jobs = set()
    affected = set()
    clips = set()
    selected_ids = []
    raw_rows = 0
    segments = 0
    with read_database(path) as conn:
        for match, sid, payload in conn.execute(
            "SELECT match_id,segment_id,segment_json FROM dual_stream_segments"
        ):
            segment = json.loads(payload)
            keys = observation_keys(segment, corpus)
            all_jobs.update(keys)
            raw_rows += len(segment["observations"])
            clips.add(str(segment["video_id"]))
            segments += 1
            if keys & targets:
                affected.add((match, sid))
                selected_ids.append(sid)
                selected_jobs.update(keys)
        stale = stored_counts(conn, affected)
        full = stored_counts(conn, None)
    return {
        "source": fingerprint(path),
        "corpus": corpus,
        "clips": len(clips),
        "segments": segments,
        "observation_rows": raw_rows,
        "observation_frames": len(all_jobs),
        "known_segments": len(affected),
        "known_observation_frames": len(selected_jobs),
        "gpu_seconds_known": gpu_seconds(len(selected_jobs)),
        "gpu_seconds_full": gpu_seconds(len(all_jobs)),
        "known_segment_ids": sorted(selected_ids),
        "known_stale": stale,
        "full_stale": full,
    }


def gpu_seconds(frames: int) -> dict[str, float]:
    if frames < 0:
        raise ValueError("frames must be nonnegative")
    return {str(t): round(frames * t, 2) for t in TIMES}


def check_gates(score: dict, double_rate_root: Path) -> dict:
    paired = score["paired_comparison"]
    error = paired["identity_error"]
    values = []
    templates = []
    contact_plans = []
    for path in sorted(double_rate_root.rglob("*.json")):
        data = json.loads(path.read_text())
        kappa = data.get("dual_rater_kappa") if isinstance(data, dict) else None
        if kappa is not None:
            values.append({"source": fingerprint(path), "value": kappa})
        if isinstance(data, dict) and data.get("rows") and "contact_sheet" in data["rows"][0]:
            contact_plans.append(
                {
                    "source": fingerprint(path),
                    "rows": len(data["rows"]),
                    "missing_now": sum(
                        not Path(r["contact_sheet"]).is_file() for r in data["rows"]
                    ),
                }
            )
        if isinstance(data, dict) and "raters" in data and "rows" in data:
            rows = data["rows"]
            slots = [r.get(k) for r in rows for k in ("rater_1_verdict", "rater_2_verdict")]
            templates.append(
                {
                    "source": fingerprint(path),
                    "rows": len(rows),
                    "blank_slots": sum(v is None for v in slots),
                    "slots": len(slots),
                }
            )

    def numeric_kappa(value):
        if isinstance(value, dict):
            return any(
                (k == "kappa" and isinstance(v, (int, float)) and math.isfinite(v))
                or numeric_kappa(v)
                for k, v in value.items()
            )
        return False

    known = numeric_kappa(score.get("dual_rater_kappa")) or any(
        numeric_kappa(v["value"]) for v in values
    )
    worsened = error["n01_a_clean_b_err"]
    improved = error["n10_a_err_b_clean"]
    # Only a necessary directional screen; a conventional equality-test p-value
    # cannot establish noninferiority, even when this screen passes.
    return {
        "paired_n": paired["n_pairs"],
        "worsened": worsened,
        "improved": improved,
        "purity_direction_pp": round(100 * (improved - worsened) / paired["n_pairs"], 4),
        "p_value_exact": error["p_value_exact"],
        "noninferiority_satisfied": False if improved < worsened else None,
        "direction_satisfied": improved >= worsened,
        "kappa_known": known,
        "existing_dual_rater_kappa": score.get("dual_rater_kappa"),
        "double_rate_results": values,
        "templates": templates,
        "contact_plans": contact_plans,
    }


def markdown(result: dict) -> str:
    g = result["gates"]
    direction = "方向门通过但非劣仍未证实" if g["direction_satisfied"] else "方向门未过"
    purity_status = "未证实" if g["direction_satisfied"] else "不满足"
    lines = [
        "# SAM2 1-c 启动条件与成本 — 2026-12-02",
        "",
        "## ① 配对硬错非劣条件",
        "",
        f"**{purity_status}**：{g['paired_n']} 对，基线干净→候选硬错 {g['worsened']}，"
        f"基线硬错→候选干净 {g['improved']}，身份纯度差 {g['purity_direction_pp']:+.2f}pp，"
        f"exact McNemar p={g['p_value_exact']}；{direction}。",
        "p>0.05 只表示未检出差异，不能证明非劣；该文件给的是 exact p，不是计划中的 mid-p。"
        "缺符合非劣方向的独立配对复验；正式非劣结论还需预先冻结容忍差、区间/判定方法和足够样本。"
        "double_bbox 独立列示，不并入硬错门。",
        "",
        "## ① κ 已知条件",
        "",
        f"**{'满足' if g['kappa_known'] else '不满足'}**：原统计 dual_rater_kappa="
        f"{json.dumps(g['existing_dual_rater_kappa'], ensure_ascii=False)}；"
        "双标目录的当前可用结果与空槽见下列留痕。",
        "",
    ]
    for t in g["templates"]:
        lines.append(
            f"- `{t['source']['path']}`：{t['rows']} 条、{t['blank_slots']}/{t['slots']} 空槽。"
        )
    for p in g["contact_plans"]:
        lines.append(
            f"- 双标图页当前缺失 {p['missing_now']}/{p['rows']}：`{p['source']['path']}`。"
        )
    for value in g["double_rate_results"]:
        lines.append(
            f"- 双标结果 `{value['source']['path']}`：`{json.dumps(value['value'], ensure_ascii=False)}`。"
        )
    lines += [
        "",
        (
            "κ 已有有效数值；空白仍不能记为 clean。"
            if g["kappa_known"]
            else "缺独立双标完成并对齐同一冻结计划后的有效 κ；空白不能记为 clean。"
        ),
        "",
        "## ② 计数口径与 SAM2 假设",
        "",
        "从 verdicts.json 中 double_bbox 的原始段，读取对应两臂数据库实际 observations。"
        "跨臂按 (比赛, clip, 原始 track, frame) 去重；不同人在同一视频帧仍各算一次 mask。"
        "再以相同比赛、轨迹和观测帧交集映射到各快照，重裁整个相交段，作为已知选段预算。"
        "同一段只有个别帧见双人，不能据此声称整段每帧都污染。"
        "这些审计 verdict 只用于离线成本，不供推理/归人/训练使用。",
        "",
        "t=0.05/0.1/0.2 秒/人帧来自本任务给定的敏感性假设，未实测 SAM2，"
        "也不是论文速度承诺；GPU-秒=N×t，单 GPU 理想计算时长。"
        "不含模型加载、提示生成、解码、I/O、重试，以及后续 OCR/ReID/语义重抽。",
        "",
        "| 审计臂 | 已评段 | double_bbox 段 | 整段观测人帧 |",
        "|---|---:|---:|---:|",
    ]
    for a in result["audit"]:
        lines.append(
            f"| {a['arm']} | {a['rated']} | {a['double_bbox']} | {a['observation_frames']:,} |"
        )
    lines += [
        "",
        f"两臂合并去重后：**{result['audit_union_frames']:,} 人帧**。",
        "对应 GPU-秒 .05/.1/.2："
        + "/".join(f"{v:,.2f}" for v in gpu_seconds(result["audit_union_frames"]).values())
        + "。",
        "",
        "### 四数据集已知选段 / 全量重裁上限",
        "",
        "区间下端是审计已知相交段的整段预算，上端是假设快照所有段都重裁的保守工作量上限，"
        "不是置信区间；无相应审计清单时，下端 0 表示未确认，实际需重裁量待测。"
        "test10 与 LAL 同场且重叠，四行不可直接求和。",
        "",
        "| 数据集 | 快照片段/段 | 观测人帧 | 已知需重裁段 | 已知重裁人帧 | GPU-秒 t=.05 | t=.1 | t=.2 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in DATASETS:
        rows = [r for r in result["inventories"] if r["dataset"] == name]
        n, f, k, kf, clips = (
            sum(r[x] for r in rows)
            for x in (
                "segments",
                "observation_frames",
                "known_segments",
                "known_observation_frames",
                "clips",
            )
        )
        ranges = [f"{kf * t:,.2f}–{f * t:,.2f}" for t in TIMES]
        lines.append(
            f"| {name} | {clips}/{n:,} | {f:,} | {k} | {kf:,} | " + " | ".join(ranges) + " |"
        )
    lines += [
        "",
        f"### {(result['scenario_rate'] or 0):.0%} 预算情景（外推假设）",
        "",
        "情景比例取各臂已评段的 double_bbox 比率的算术平均，见上方审计表；"
        "两臂并非两个独立总体样本，其抽样偏长段/已归人球员。"
        "仅为采购预算假设，将该比例移用到各快照，假定污染与段长度独立，"
        "段数、人帧分别向上取整；不能把本表称为其他数据集实测污染率或统计置信区间。",
        "",
        "| 数据集 | 情景段数 | 情景人帧 | GPU-秒 .05/.1/.2 |",
        "|---|---:|---:|---|",
    ]
    for name in DATASETS:
        rows = [r for r in result["inventories"] if r["dataset"] == name]
        if result["scenario_rate"] is None:
            lines.append(f"| {name} | 待测 | 待测 | 待测 |")
            continue
        n = math.ceil(sum(r["segments"] for r in rows) * result["scenario_rate"])
        f = math.ceil(sum(r["observation_frames"] for r in rows) * result["scenario_rate"])
        lines.append(
            f"| {name} | {n:,} | {f:,} | "
            + "/".join(f"{v:,.2f}" for v in gpu_seconds(f).values())
            + " |"
        )
    lines += [
        "",
        "### 已存特征与台账过期计数",
        "",
        "每格为已知选段 / 全量上限；仅统计下面列出的本地快照，不扫描或修改其他库。"
        "768/512 为 dual_stream_segments 的实际向量行，OCR 为非空 jersey prediction；"
        "segment_evidence 分最新段包数与含历史 revision 的全部行数。"
        "原型/决策/语义元数据为引用这些段的全部已存行（含历史版本），不声称都是当前活跃版本。"
        "`缺表` 表示该库不具备台账，不能解释为当前系统没有台账。",
        "",
        "| 数据集/比赛 | 768 向量 | 512 向量 | 特征包 | OCR 预测 | segment_evidence 最新 | 历史行 | 原型 | 决策 | 语义元数据 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in result["inventories"]:
        cells = []
        for key in (
            "appearance_768",
            "appearance_512",
            "feature_payloads",
            "jersey_predictions",
            "segment_evidence_latest",
            "segment_evidence_history",
            "prototypes",
            "decisions",
            "metadata",
        ):
            a, b = r["known_stale"].get(key), r["full_stale"].get(key)
            cells.append("缺表" if a is None or b is None else f"{a:,}/{b:,}")
        lines.append(f"| {r['dataset']}/{r['corpus']} | " + " | ".join(cells) + " |")
    lines += ["", "审计原始两臂自身的已知失效行（与上表重叠，不累加）：", ""]
    for a in result["audit"]:
        c = a["stale"]
        lines.append(
            f"- {a['arm']}：768/512 向量 {c['appearance_768']}/{c['appearance_512']}，"
            f"特征包 {c['feature_payloads']}，OCR {c['jersey_predictions']}，"
            f"segment_evidence 最新/历史 {c['segment_evidence_latest']}/{c['segment_evidence_history']}。"
        )
    lines += [
        "",
        "重裁后，受影响段的外观向量（768/512）、质量、号码读数/票、palette、角色/队别后验及"
        "其 segment_evidence 整包须重新物化；引用它们的原型、归属决策与影子评分也需重评。"
        "只更换 mask 而保持观测几何时，帧号/时刻等原始几何可复用；不得原地覆盖不可变历史。",
        "",
        "## ③ 结论与交接",
        "",
        "**建议：继续门控，先补有效独立双标 κ 与配对硬错方向非劣证据，再决定启动 1-c。**",
        "",
        "### 范围限制",
        "",
        "默认源：test10 为审计 l2g2 的 234 段；LAL 为本地历史 6071 段；OKC 为 recovered 历史 5525 段；"
        "MuPNIT 为五场冻结基线 2776 段，逐场计数见后。它们不是 current-state 中 6231/3153 的当前全量，"
        "也不是 LAL 7147 段双视图或 L2f 4099 段；预算只覆盖所列快照。"
        "OKC 224 段目录的历史观测可计数，但当前远端缺 144 个视频，成本不代表可执行就绪。",
        "",
        "LAL 当前 L0 7147 段与 revision 162/163/164 的证据库位于远端："
        "`/root/autodl-tmp/lal-vit768-replay/machine-evidence.sqlite3`，512 源在 `lal-vit512/`。"
        "本轮不访问远端；已知选段在该库实际影响多少双视图/各 revision 行数为**待核**，"
        "不能用本地历史库的缺表或 test10 空表写成 0。下次将冻结副本通过 --dataset 接入即可复算。",
        "",
        "### 逐场计数与输入留痕",
        "",
    ]
    for r in result["inventories"]:
        lines.append(
            f"- {r['dataset']}/{r['corpus']}：{r['clips']} clip、{r['segments']:,} 段、"
            f"{r['observation_frames']:,} 去重人帧（原观测行 {r['observation_rows']:,}）；"
            f"已知受影响段 `{','.join(r['known_segment_ids']) or '无对应审计清单'}`。"
        )
    for source in result["sources"]:
        lines.append(
            f"- `{source['path']}` — SHA256 `{source['sha256']}`（{source['bytes']:,} B）。"
        )
    lines += [
        "",
        "### 复现",
        "",
        "```bash",
        "uv run python scripts/estimate_sam2_cost.py --format markdown",
        "uv run pytest -p no:cacheprovider tests/test_sam2_cost_estimate.py -q",
        "uv run ruff check .",
        "uv run ruff format --check scripts/estimate_sam2_cost.py tests/test_sam2_cost_estimate.py",
        "```",
        "",
        "脚本只读输入并输出 stdout；报告为唯一报告产物，交接信息内嵌于此，未另建 handoff 文件。",
    ]
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--verdicts", type=Path, default=ROOT / "var/l2-blind-audit-20261202/verdicts.json"
    )
    parser.add_argument(
        "--score", type=Path, default=ROOT / "var/eval-blind/l2g-vs-baseline-mcnemar.json"
    )
    parser.add_argument("--double-rate-root", type=Path, default=ROOT / "var/double-rate-20261202")
    parser.add_argument("--dataset", action="append", default=[], metavar="NAME=CORPUS=DATABASE")
    parser.add_argument("--audit-db", action="append", default=[], metavar="ARM=DATABASE")
    parser.add_argument("--format", choices=("json", "markdown"), default="json")
    args = parser.parse_args()
    audits = DEFAULT_AUDIT.copy()
    for spec in args.audit_db:
        arm, path = spec.split("=", 1)
        audits[arm] = Path(path)
    sources = default_sources()
    overrides = [spec.split("=", 2) for spec in args.dataset]
    if overrides:
        names = {name for name, _, _ in overrides}
        if names - set(DATASETS):
            parser.error(f"unknown datasets: {sorted(names - set(DATASETS))}")
        sources = [row for row in sources if row[0] not in names]
        sources += [(name, corpus, Path(path)) for name, corpus, path in overrides]
    if len({p.resolve() for _, _, p in sources}) != len(sources):
        parser.error("duplicate dataset database; each snapshot must be counted once")
    verdicts = json.loads(args.verdicts.read_text())
    targets, audit = load_targets(verdicts, audits)
    rates = [a["rate"] for a in audit if a["rate"] is not None]
    gates = check_gates(json.loads(args.score.read_text()), args.double_rate_root)
    inventories = []
    for name, corpus, path in sources:
        inventories.append({"dataset": name, **inventory(path, corpus, targets)})
    result = {
        "schema": "sam2-cost-estimate-v1",
        "date": "2026-12-02",
        "gates": gates,
        "audit": audit,
        "audit_union_frames": len(targets),
        "scenario_rate": sum(rates) / len(rates) if rates else None,
        "inventories": inventories,
        "seconds_per_person_frame_assumptions": TIMES,
        "sources": [
            fingerprint(p)
            for p in dict.fromkeys(
                [
                    args.verdicts,
                    args.score,
                    *audits.values(),
                    *(r[2] for r in sources),
                    *(Path(t["source"]["path"]) for t in gates["templates"]),
                    *(Path(p["source"]["path"]) for p in gates["contact_plans"]),
                    *(Path(v["source"]["path"]) for v in gates["double_rate_results"]),
                ]
            )
        ],
    }
    print(
        markdown(result)
        if args.format == "markdown"
        else json.dumps(result, ensure_ascii=False, indent=2),
        end="\n" if args.format == "json" else "",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
