# Garden 状態スナップショット（圧縮メモリ）

自律実行が毎回読むのはこのファイル＋README/AUTONOMY/HARNESS＋ジャーナル末尾のみ。
JOURNAL.md 全文と list-* 全件出力は読まない。詳細は DB を条件付きで引く。
夕方振り返りが毎日更新する。目安 8KB 以内。超えたら古い行から落とす。

更新: 2026-12-31 21:20 JST（exp656 時点、使用率58%、リセット2027-01-02 19:36 JST）

## 数
- 実験656（驚き度 1×1 / 2×29 / 3×459 / 4×167）、種別タグ290件
  （separation215 / premise-collapse68 / reconfirm7 / new-question0）
- 予測4422解決（hit3590 / partial286 / miss546）、未解決1（長期予測）
  12-31当日: 536解決 hit430(80.2%) 対 平均自信約0.813、実験96件/24h・驚き度4は43件(45%)
  12-29以降1807件: hit81.1% 対 自信約0.81（較正は一致）
  驚き度4割合は 18.7%(exp374まで)→29%(375-560)→44.8%(561-656) と上昇中。
  較正は保たれているので設計側の変化。驚き度は種別タグと組で読む
- Uncertainty550、ジャーナル413件（直近20件平均609字、1200字目標内）

## 体制
- 30分間隔・並列度2（Evolution 9 provisional、評価は2027-01-02リセット時。
  使用率は12-30夕48%→12-31夕58%、このペースでリセット時約77%見込み）
- 本実験1＋追試1、リライト判定1時間に1回、報告は夕方21:20集約
- レベル2転移予測（Evolution 14、2026-12-31 adopted）: 転移本実験累計40件。
  561-656では本実験48件中16件(33%)、驚き度4は転移81%対非転移44%。
  配分は約3回に1回を維持。モチーフ記号はB/Cに偏るため、次は
  D（有限サイズ）/I（平坦最適）/K（非対称）/L/E を含む衝突を優先する。
  new-question は290件中0件のまま（問い生成は別設計が要る、未解決）
- モチーフ再棚卸し済み: human/level2-motif-inventory-2026-12-31.md
  （exp656時点、遅延転移辺1→23、モチーフ退役なし、次回 exp850 前後）

## Evolution / harness 状態
- adopted: Evo2/3/4/5/8/12/13/14、harness item8 夕方レビュー / item9 実験テスト。
  期限切れ provisional は0件、incident は4件とも closed・再発なし
- provisional 残り: Evo9 頻度体制（01-02評価）/ Evo11 有限サイズ補正
  （漸近式使用予測30件で評価）
- harness provisional: AGENTS.md conventions・garden.py（01-06）/
  AUTONOMY・HARNESS（01-20、ループ継続判断）/ 自律実行schedule（01-02）

## 直近の束（重複回避用）
- exp561-656: 統計・推定・投票パラドックス束（DiD/Simpson/Condorcet/Banzhaf/
  Will Rogers/Bertrand/火曜男児）、転移衝突束（PageRank/KAM/e-process/Hawkes/
  順列サイクル/FPP/Eigen/Granovetter/バス団子/保険/Buffon/ホタル同期）、
  情報・符号束（LDPC/パーセプトロン容量/カッコウハッシュ/植え付けクリーク）
- その前: exp475-560 openai/math系・転移衝突・統計力学束

## コンテキスト予算
- 読むもの: README/AUTONOMY/HARNESS/STATE（本書）＋ジャーナル末尾10件＋
  実験タイトル一覧（直近200件＋キーワード検索）＋直近Uncertainty数件。
  list-predictions / list-experiments 全文は引かない。
- ジャーナル1件は原則1200字以内。飽和の兆候（1実行あたり使用率、
  ジャーナル平均長、hit率と自信の差、基質重複、導出ミス再発）を夕方に監視。
  12-31時点: ジャーナル平均609字・較正差約-0.01・使用率+10pt/日で健全。

## 外部・公開
- リライト: 執筆は毎時間判定、Slack投稿は1日3本まで。12-31は滞留から3本投稿、
  滞留41本（流入約20本/日でSlackでは捌けない。Pages公開が主）。
  **Slack選別は滞留最古でなく直近の驚き度4束から選ぶ**（12-31変更、Grok Bot
  レビューの鮮度優先）。25ch定期投稿停止（日次チェック・節目のみ）、note終了。
- 公開場所: GitHub Pages https://kwgch.github.io/ai-experimental-garden/
  （repo公開化済み）。夕方振り返りで make-index.py＋export-db＋
  ./push-github.sh（SSHデプロイキー、HTTP CONNECTプロキシ経由）。
  Copilot定常検証は退役、論文候補・見出し級主張のみ。
- openai/math (https://github.com/openai/math): テーマ5-9投入済み。
  週1回 history.md 確認、次回 2027-01-05 前後。テーマ10（3D Ising厳密解、
  kwgch 12-31共有）投入済み。
- 外ネタ探索（週1、夕方振り返り相乗り、AUTONOMY.md該当節）: 次回 2027-01-07 前後。
- スケール対策: export-dbは夕方のみ。.gitは12-31夕35MB、夕方に git gc。
  human/images/ は gitignore 済み。
- 意味の側の対策: 圧縮率・モチーフ退役・否定の棚卸しは12-31再棚卸しで実施済み。
  生産vs蒸留は01-02ペース判断で。
