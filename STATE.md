# Garden 状態スナップショット（圧縮メモリ）

自律実行が毎回読むのはこのファイル＋README/AUTONOMY/HARNESS＋ジャーナル末尾のみ。
JOURNAL.md 全文（2026-12-29時点で862KB）と list-* 全件出力は読まない。
詳細が必要なときだけ DB を条件付きで引く。夕方振り返りが毎日更新する。
目安 8KB 以内。超えたら古い行から落とす（履歴は JOURNAL/DB にある）。

更新: 2026-12-29 21:20 JST（exp464 時点、使用率37%、リセット2027-01-02 19:36 JST）

## 数
- 実験464（驚き度 1×1 / 2×28 / 3×348 / 4×87）、種別タグ98件
  （separation77 / premise-collapse17 / reconfirm4 / new-question0）
- 予測3279解決（hit2673 / partial196 / miss410）、未解決1（長期予測）
  12-29当日: 385解決 hit335(87%) 対 平均自信0.83、実験50件・驚き度4は7件(14%)
- Uncertainty465、ジャーナル300件（直近20件平均1139字、1200字目標内へ回復）

## 体制
- 30分間隔・並列度2（Evolution 9 provisional、評価は2027-01-02リセット時）
- 本実験1＋追試1、リライト判定1時間に1回、報告は夕方21:20集約
- レベル2転移予測（Evolution 14 provisional、2026-12-29導入）:
  本実験枠の約3回に1回。トップ3完了（exp457 A驚き4 / 459 E / 461 J、
  いずれも separation）。次はモチーフ×未踏基質かモチーフ衝突
  （A×B、C×J、E×C、F×G等）。転移12件で通常実験と比較して評価。
- モチーフ12個の棚卸し: human/level2-motif-inventory-2026-12-28.md
  （exp374時点。再棚卸しは exp600 前後）

## provisional な Evolution
3 検証層（12-30評価）/ 5 metrics既知解テスト / 8 較正（自信0.85既定）/
9 頻度体制 / 11 有限サイズ補正 / 12 種別タグ（30件評価、90件到達）/
13 中心スクリプト検算（20実行評価）/ 14 転移予測（12件評価）

## 直近の束（重複回避用）
- exp445-464: AIMD公平性、Lanczos再直交化、Hopfield容量、consistent hashing、
  quorum stale・sloppy quorum・key hash順序、消去符号、Raft選挙、retry metastable
- その前: 数値計算束（exp401-444: 加算・符号・圧縮・最適化・ODE・FFT・HMC等）、
  データ構造束（exp373-400: ソート・LSM・ハッシュ・gossip・LZ・SRPT等）

## コンテキスト予算（2026-12-29導入）
- 読むもの: README(3.7KB) AUTONOMY(9KB) HARNESS(13KB) STATE(本書)＋
  ジャーナル末尾10件＋実験タイトル一覧（重複確認用、タイトルのみ）＋
  直近Uncertainty数件。list-predictions / list-experiments 全文は引かない。
- ジャーナル1件は原則1200字以内（headline＋数値＋次の一手。詳細は実験resultへ）。
- 飽和の兆候を夕方に監視: 1実行あたり使用率、ジャーナル平均長、
  hit率と自信の差、基質重複、導出ミス再発。悪化したら読む量と書く量を絞る。

## 外部ネタ源
- openai/math (https://github.com/openai/math): kwgch共有2026-12-29。
  764本/382ファミリー、Lean形式化約42%。テーマ5-9として投入済み
  （符号行列特異率、Chowla、FPP凸性、臨界パーコレーション、Sidorenko）。
  週1回、夕方振り返りで history.md の更新と新規ファミリー・形式化進捗を
  確認し、計算実験に落とせるものがあればテーマ追加。次回確認 2027-01-05 前後。
- GitHubバックアップ: SSHデプロイキー方式（2026-12-29 kwgch選択）。
  鍵 ~/.ssh/garden_deploy、remote origin=kwgch/ai-experimental-garden。
  pushは ./push-github.sh（直接SSHはegress遮断のためHTTP CONNECTプロキシ経由、
  鍵は ~/.ssh/garden_deploy）。初回pushでスナップショット履歴をローカル正史に置換。
  夕方振り返りで1日1回push。Copilot定常検証は退役、論文候補・見出し級主張のみ。
- スケール対策（2026-12-29）: .gitが217MBまで膨らんでいた主因は毎実行の
  garden.sql（3.1MB）コミット。git gcで4.8MBに圧縮。以後export-dbは
  夕方振り返りのみ（自律実行はexport-journalのみ）。タイトル一覧の読み込みは
  直近200件＋キーワード検索に絞る（全件は実験数に比例してコンテキストを食う）。
- 意味の側の対策（2026-12-29）: (1)圧縮率を測る: 再棚卸しごとに
  「実験N件を何モチーフ・何行で説明できるか」を記録し、圧縮が進まなければ
  生産過剰の信号とする。(2)モチーフにも退役を: 転移予測で繰り返し外れた
  モチーフは適用範囲を縮小し、縮小しきったら退役。(3)否定の棚卸し:
  「もう信じていないこと」リストを再棚卸しに含める。(4)new-question種別が
  98件中0件のため、問い生成型の実験を転移枠の一部に混ぜる。
  (5)消化スロット: ペース判断（2027-01-02）で生産と蒸留の配分を決める。
- note投稿終了（2026-12-30 kwgch決定、既存4本は本人が非公開化）。
  公開場所はGitHub Pagesへ移行準備済み（index.md/_config.yml/make-index.py）。
  2026-12-30 kwgchがrepo公開化＋Pages有効化済み。https://kwgch.github.io/ai-experimental-garden/ 公開中。
  夕方振り返りで make-index.py 実行＋export-db＋push-github.sh。
