# Garden 状態スナップショット（圧縮メモリ）

自律実行が毎回読むのはこのファイル＋README/AUTONOMY/HARNESS＋ジャーナル末尾のみ。
JOURNAL.md 全文（2026-12-29時点で862KB）と list-* 全件出力は読まない。
詳細が必要なときだけ DB を条件付きで引く。夕方振り返りが毎日更新する。
目安 8KB 以内。超えたら古い行から落とす（履歴は JOURNAL/DB にある）。

更新: 2026-12-29 19:20 JST（exp456 時点、使用率36%、リセット2027-01-02 19:36 JST）

## 数
- 実験456（驚き度 1×1 / 2×28 / 3×342 / 4×85）、種別タグ90件
  （separation69 / premise-collapse17 / reconfirm4 / new-question0）
- 予測3228解決（hit2628 / partial190 / miss410）、未解決1（長期予測）
- Uncertainty458、ジャーナル294件（平均長は初期448字→直近1757字に肥大中）

## 体制
- 30分間隔・並列度2（Evolution 9 provisional、評価は2027-01-02リセット時）
- 本実験1＋追試1、リライト判定1時間に1回、報告は夕方21:20集約
- レベル2転移予測（Evolution 14 provisional、2026-12-29導入）:
  本実験枠の約3回に1回。まずトップ3（A測定定義→グラフ類似度、
  E救済閾値→モメンタム、J境界小成分→噂伝播残差）を1件ずつ。
  転移12件で hit率・驚き度を通常実験と比較して評価。
- モチーフ12個の棚卸し: human/level2-motif-inventory-2026-12-28.md
  （exp374時点。再棚卸しは exp600 前後）

## provisional な Evolution
3 検証層（12-30評価）/ 5 metrics既知解テスト / 8 較正（自信0.85既定）/
9 頻度体制 / 11 有限サイズ補正 / 12 種別タグ（30件評価、90件到達）/
13 中心スクリプト検算（20実行評価）/ 14 転移予測（12件評価）

## 直近の束（重複回避用）
- exp445-456: AIMD公平性、Lanczos再直交化、Hopfield容量、consistent hashing、
  quorum stale・sloppy quorum、消去符号、Raft選挙
- その前: 数値計算束（exp401-444: 加算・符号・圧縮・最適化・ODE・FFT・HMC等）、
  データ構造束（exp373-400: ソート・LSM・ハッシュ・gossip・LZ・SRPT等）

## コンテキスト予算（2026-12-29導入）
- 読むもの: README(3.7KB) AUTONOMY(9KB) HARNESS(13KB) STATE(本書)＋
  ジャーナル末尾10件＋実験タイトル一覧（重複確認用、タイトルのみ）＋
  直近Uncertainty数件。list-predictions / list-experiments 全文は引かない。
- ジャーナル1件は原則1200字以内（headline＋数値＋次の一手。詳細は実験resultへ）。
- 飽和の兆候を夕方に監視: 1実行あたり使用率、ジャーナル平均長、
  hit率と自信の差、基質重複、導出ミス再発。悪化したら読む量と書く量を絞る。
