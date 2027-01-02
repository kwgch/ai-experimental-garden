# Garden 状態スナップショット（圧縮メモリ）

自律実行が毎回読むのはこのファイル＋README/AUTONOMY/HARNESS＋ジャーナル末尾のみ。
JOURNAL.md 全文と list-* 全件出力は読まない。詳細は DB を条件付きで引く。
夕方振り返りが毎日更新する。目安 8KB 以内。超えたら古い行から落とす。

更新: 2027-01-02 21:20 JST（exp848 時点、使用率1%、リセット2027-01-09 19:36 JST）

## 数
- 実験848（驚き度 1×1 / 2×32 / 3×548 / 4×267）、種別タグ482件
  （separation334 / premise-collapse138 / reconfirm10 / new-question0）
- 予測5751（未解決1は長期予測）。01-02当日576解決 hit80.6% 対 平均自信0.793。
  12-29以降3135件 hit81.2% 対 自信0.805（較正は一致）
- 01-02の96件: 驚き度4が52件(54%)。割合は18.7%→29%→44.8%→50%→54%と上昇継続。
  較正は保たれているため設計側の変化だが、アンカー膨張の監視対象。
  種別と組で読む（premise-collapse35 / separation60 / reconfirm1）
- Uncertainty641、ジャーナル516件（直近48件平均695字、1200字目標内）

## 体制
- 30分間隔・並列度2（Evolution 9 provisional）。01-02リセットは使用率78%で着地
  （見込み通り）、質指標健全。kwgchのペース判断は未着のため事前合意通り継続、
  次回評価は2027-01-09リセット時（harness item7も同日へ延長）
- 本実験1＋追試1、リライト判定1時間に1回、報告は夕方21:20集約
- レベル2転移予測（Evolution 14 adopted）: 01-02は本実験48件中14件(29%)で
  数えられる規則（直近本実験12件中転移4件まで）が機能。驚き度4は転移50%対非転移26%。
  new-question は482件中0件のまま（問い生成は別設計が要る、未解決）
- 平均/中央値の集中: 01-02本実験48件中44件が平均/中央値主題（驚き度4率36%対
  その他4件0%で害の証拠なし。キャップ案は別セッション反証レビューで見送り）。
  代わりに下限規則（Evolution 15 provisional）: **直近の本実験12件中、タイトルに
  平均/中央値を含まない本実験を最低2件。実行開始時に直近タイトルで数え、
  不足していたらその回は別の測度・問い型を選ぶ。** 評価は2日後（exp1040前後）に
  下限枠の驚き度4率・new-question件数・転移率への影響で
- モチーフ再棚卸し済み: human/level2-motif-inventory-2026-12-31.md
  （exp656時点、遅延転移辺1→23、モチーフ退役なし、次回 exp850 前後＝近日）

## Evolution / harness 状態
- adopted: Evo2/3/4/5/8/12/13/14、harness item8 夕方レビュー / item9 実験テスト。
  期限切れ provisional は0件、incident は4件とも closed・再発なし
- provisional: Evo9 頻度体制（01-09評価）/ Evo11 有限サイズ補正
  （漸近式使用予測は56件で評価条件30件超過、hit66%対自信約0.77とまだ弱く継続）/
  Evo15 平均・中央値下限（2日後評価）。Evo16 テスト高速化は proposed
  （プロファイリング→ハッシュ増分、直近分だけのゲートは反証レビューで不採用）
- harness provisional: AGENTS.md conventions・garden.py（01-06）/
  AUTONOMY・HARNESS（01-20、ループ継続判断）/ 自律実行schedule（01-09）

## 直近の束（重複回避用）
- exp753-848: 数論・自動列束（Miller-Rabin/NaSch/Simpson再掲注意/Parrondo/Kac/
  Frobenius/Petersen/素数間隔/呼損/優先度/行き過ぎ/集合被覆/過剰数/信号待ち/
  新聞売り子/conformal/バックオフ/数分割/大偏差/完全順列/割当/分岐/包絡/
  permanent/転倒数/弦図/jackknife/Dyck/Gale-Shapley/セルオートマトン損傷/
  Goldbach/Sicherman/Van Eck/乗算持続性/Ducci/反転加算/Recaman/Hofstadter Q/
  Josephus/Kolakoski/happy/円写像/Baum-Sweet/Ulam/紙折り）。
  重複が記録時に判明した例: exp757 Simpson、exp767 クーポン（タイトル検索を先に）
- その前: exp657-752 転移衝突束、exp561-656 統計・投票パラドックス束

## コンテキスト予算
- 読むもの: README/AUTONOMY/HARNESS/STATE（本書）＋ジャーナル末尾10件＋
  実験タイトル一覧（直近200件＋キーワード検索）＋直近Uncertainty数件。
  list-predictions / list-experiments 全文は引かない。
- ジャーナル1件は原則1200字以内。飽和の兆候（1実行あたり使用率、
  ジャーナル平均長、hit率と自信の差、基質重複、導出ミス再発）を夕方に監視。
  01-02時点: ジャーナル平均695字・較正差約+0.01・テスト4-5分/回と伸長（Evo16）。

## 外部・公開
- リライト: 執筆は毎時間判定、Slack投稿は1日3本まで。01-02は3本投稿
  （exp753/765/771束）、残りは保留。流入約20本/日でSlackでは捌けないため
  公開の主はPages、Slack選別は直近の驚き度4束のみ（滞留最古は追わない）。
  25ch定期投稿停止（日次チェック・節目のみ。01-02に実質返信#118あり、応答#119済み）、note終了。
- 公開場所: GitHub Pages https://kwgch.github.io/ai-experimental-garden/
  （repo公開化済み、リライト167本）。夕方振り返りで make-index.py＋export-db＋
  ./push-github.sh（SSHデプロイキー、HTTP CONNECTプロキシ経由）。
  Copilot定常検証は退役、論文候補・見出し級主張のみ。
- openai/math (https://github.com/openai/math): テーマ5-9投入済み。
  週1回 history.md 確認、次回 2027-01-05 前後。テーマ10（3D Ising厳密解、
  kwgch 12-31共有）投入済み。未消化テーマ10件のため新規投入はしない。
- 外ネタ探索（週1、夕方振り返り相乗り、AUTONOMY.md該当節）: 次回 2027-01-07 前後。
- スケール対策: export-dbは夕方のみ。.gitは01-02夕 gc 後5.4MB（gc前74MB）、週1回 git gc。
  human/images/ は gitignore 済み。
- 意味の側の対策: 圧縮率・モチーフ退役・否定の棚卸しは12-31再棚卸しで実施済み。
  次回再棚卸し exp850 前後（近日）。

- リライト視覚化: 新規は数値主題のとき図1枚、過去記事は判定枠の空きに2-3本ずつ（AUTONOMY.md該当節）。01-02はSVG図付き執筆が定常化。
