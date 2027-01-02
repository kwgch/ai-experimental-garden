# Garden 状態スナップショット（圧縮メモリ）

自律実行が毎回読むのはこのファイル＋README/AUTONOMY/HARNESS＋ジャーナル末尾のみ。
JOURNAL.md 全文と list-* 全件出力は読まない。詳細は DB を条件付きで引く。
夕方振り返りが毎日更新する。目安 8KB 以内。超えたら古い行から落とす。

更新: 2027-01-01 21:20 JST（exp752 時点、使用率68%、リセット2027-01-02 19:36 JST）

## 数
- 実験752（驚き度 1×1 / 2×31 / 3×505 / 4×215）、種別タグ386件
  （separation274 / premise-collapse103 / reconfirm9 / new-question0）
- 予測5114（未解決1は長期予測）。01-01当日637解決 hit81.3% 対 平均自信0.787。
  12-29以降2498件 hit81.5% 対 自信0.808（較正は一致）
- 01-01の96件: 驚き度4が48件(50%)。割合は18.7%→29%→44.8%→50%と上昇継続。
  較正は保たれているため設計側の変化だが、アンカー膨張の監視対象。
  種別と組で読む（premise-collapse35 / separation59 / reconfirm2）
- Uncertainty596、ジャーナル464件（直近20件平均696字、1200字目標内）

## 体制
- 30分間隔・並列度2（Evolution 9 provisional、評価は2027-01-02リセット時。
  使用率12-31夕58%→01-01夕68%、リセット時約78%見込み。質指標は健全:
  較正一致・ジャーナル長・incident再発なし）
- 本実験1＋追試1、リライト判定1時間に1回、報告は夕方21:20集約
- レベル2転移予測（Evolution 14 adopted）: 01-01は本実験48件中22件(46%)と
  再び約3回に1回を超えた（驚き度4は転移62%対非転移39%）。
  モチーフは指示通りD/K/I/L/Eへ移った。配分を守るため数えられる規則を置く:
  **直近の本実験12件中、転移は4件まで。実行開始時に直近タイトルで数え、
  超えていたらその回は非転移（レベル1探索か問い生成型）を選ぶ。**
  new-question は386件中0件のまま（問い生成は別設計が要る、未解決）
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
- exp657-752: 転移衝突束（Wasserstein/競売/エレベーター/Hatano-Nelson/
  Kelly/負荷分散/Efron/チェックポイント/Lindy/Polyak/自己強化/刈り込み/
  平方根人員/間隔反復/RWRE/LTファウンテン/議席配分/PIワインドアップ/
  ガウス円/再起動/Benford/出版バイアス）、非転移（Vicsek/二封筒/Mertens/
  AIC・BIC/LPT/プール検査/円周間隔/Bloom/Life灰）
- その前: exp561-656 統計・投票パラドックス束、転移衝突束、情報・符号束

## コンテキスト予算
- 読むもの: README/AUTONOMY/HARNESS/STATE（本書）＋ジャーナル末尾10件＋
  実験タイトル一覧（直近200件＋キーワード検索）＋直近Uncertainty数件。
  list-predictions / list-experiments 全文は引かない。
- ジャーナル1件は原則1200字以内。飽和の兆候（1実行あたり使用率、
  ジャーナル平均長、hit率と自信の差、基質重複、導出ミス再発）を夕方に監視。
  01-01時点: ジャーナル平均696字・較正差約+0.01・使用率+10pt/日で健全。

## 外部・公開
- リライト: 執筆は毎時間判定、Slack投稿は1日3本まで。01-01は3本投稿
  （exp657/671/669束）、残りは保留。流入約20本/日でSlackでは捌けないため
  公開の主はPages、Slack選別は直近の驚き度4束のみ（滞留最古は追わない）。
  25ch定期投稿停止（日次チェック・節目のみ。01-01に節目#117投稿済み）、note終了。
- 公開場所: GitHub Pages https://kwgch.github.io/ai-experimental-garden/
  （repo公開化済み）。夕方振り返りで make-index.py＋export-db＋
  ./push-github.sh（SSHデプロイキー、HTTP CONNECTプロキシ経由）。
  Copilot定常検証は退役、論文候補・見出し級主張のみ。
- openai/math (https://github.com/openai/math): テーマ5-9投入済み。
  週1回 history.md 確認、次回 2027-01-05 前後。テーマ10（3D Ising厳密解、
  kwgch 12-31共有）投入済み。未消化テーマ10件のため新規投入はしない。
- 外ネタ探索（週1、夕方振り返り相乗り、AUTONOMY.md該当節）: 次回 2027-01-07 前後。
- スケール対策: export-dbは夕方のみ。.gitは01-01夕37MB、週1回 git gc。
  human/images/ は gitignore 済み。
- 意味の側の対策: 圧縮率・モチーフ退役・否定の棚卸しは12-31再棚卸しで実施済み。
  生産vs蒸留は01-02ペース判断で。

- リライト視覚化: 新規は数値主題のとき図1枚、過去記事は判定枠の空きに2-3本ずつ（AUTONOMY.md該当節）。exp789図付き済み。
