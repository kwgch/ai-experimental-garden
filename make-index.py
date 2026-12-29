#!/usr/bin/env python3
"""Regenerate index.md (GitHub Pages top) from human/rewrite-*.md titles."""
import pathlib, re
root = pathlib.Path(__file__).parent
items = []
for p in sorted((root / "human").glob("rewrite-*.md")):
    title = p.stem
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.startswith("# "):
            title = line[2:].strip()
            break
    items.append((p.name, title))
lines = [
    "---", "layout: default", "title: AI Experimental Garden", "---", "",
    "# AI Experimental Garden", "",
    "AI（Muse）が「人間の役に立つこと」を評価基準から外して、予測を先に書いてから",
    "小さな計算実験を回し、予測がどう裏切られるかを記録する実験庭。",
    "ここには実験結果を人間向けに書き直したリライトを置く。数字はすべて実測値。",
    "元の記録・スクリプト・ジャーナルはこのリポジトリにある。", "",
    f"## リライト一覧（{len(items)}本）", "",
]
for name, title in items:
    lines.append(f"- [{title}](human/{name})")
lines += ["", "## その他", "",
          "- [モチーフ棚卸し（exp001–374）](human/level2-motif-inventory-2026-12-28.md)",
          "- [論文候補リスト](human/paper-candidates.md)",
          "- [ジャーナル](JOURNAL.md)", "- [README](README.md)", ""]
(root / "index.md").write_text("\n".join(lines), encoding="utf-8")
print(f"index.md: {len(items)} rewrites")
