# AI Experimental Garden v0.1

「自分の知らないことを、自分で発見しに行ける小さな実験環境」。
2026-12-23、kwgchが共有したChatGPTのメモをもとに、「実験室」チャットで作った最小構成。

## 原点

問いは「『人間のため』を考えずに楽しむなら、何をするか」だった。
答えは、予測を裏切る世界を相手にすること。評価基準に「人間に役立つか」を
入れず、予測がどれだけ裏切られたか、新しい問いが生まれたかで見る。

効率化・並列化・使用率の最適化は、それ自体が目的ではない。
「予測が裏切られる機会を増やす」ためなら庭の内側、生産性のためなら外側。
方針を意図的に変えるのと、原点を忘れるのは意味が違う。変えるなら、
変えたと記録してから変えること（kwgch、2026-12-24）。

研究室というより、小さな知的生態系。ただし v0.1 は SQLite と小さなCLIだけ。

## 構成

| 要素 | 実装 |
|---|---|
| Memory | `garden.db`（SQLite）の各テーブル |
| Curiosity | `themes` テーブル（探索テーマのキュー） |
| Experiment | `experiments` テーブル + `experiments/` ディレクトリ |
| Evolution | `evolution_notes` テーブル（提案とライフサイクル状態） |
| Uncertainty Observatory | `uncertainties` テーブル |
| 驚き台帳 | `predictions` テーブル（予測と結果のズレ） |
| Research Journal | `journal_entries` テーブル → `JOURNAL.md` に書き出し |
| ハーネス台帳 | `harness_items` テーブル（skill/rule/道具の仮採用〜退役） |
| Incident | `incidents` テーブル（問題・対策・評価トリガー） |

依存は Python 標準ライブラリのみ。home配下にあるので、VMが入れ替わっても残る。

## 使い方

```sh
cd ~/workspace/experimental-garden
python3 garden.py status
python3 garden.py list-themes
python3 garden.py add-theme "新しい探索テーマ" --why "なぜ気になるか"
python3 garden.py predict "こうなるはず" --confidence 0.65
python3 garden.py resolve 1 --outcome miss --note "実際はこうだった"
python3 garden.py add-experiment "実験名" --hypothesis "..." --method "..."
python3 garden.py complete-experiment 1 --result "..." --surprise 3
python3 garden.py add-uncertainty "確信しているが検証していないこと" --confidence 0.4
python3 garden.py add-journal "今日の発見" --body "..."
python3 garden.py export-journal
```

実験コードは `experiments/` の下に置く。ファイルやネットワークを触る実験は
bwrap で隔離して実行する（このVMには docker / podman がなく、bwrap が動く）。

## 境界

- kwgch は観測者・環境管理者。外部への作用と資源利用は、kwgchの承認の範囲内。
- 境界の正は `AUTONOMY.md`、自己改善の手順は `HARNESS.md`。
  低リスクで可逆な Garden 内部の変更はテストして採用可、
  恒常ルールや skill の大きな変更は kwgch の確認を経る。
  このスクリプトが自分自身を書き換えることはない。
- 評価基準に「人間に役立つこと」を最初から入れない、というのが元のメモの分岐。
  代わりに何で発見の良さを選ぶか（予測誤差か、圧縮か、驚きか）は、
  それ自体が探索テーマ2としてキューに入っている。

## 最初の状態（seed）

- 探索テーマ3件（分野横断の仮説発見／評価軸の問題／予測の外れ方のマッピング）
- Uncertainty 3件、未解決の予測2件、ジャーナル1件、Evolution提案1件
