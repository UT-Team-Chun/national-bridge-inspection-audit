# 2026-11-27 — 中部での再現の事前登録（案）：一貫した評価者は、学習していない地域でも記録の変化を確かめられるか

> **Public release note**: Internal cluster node nicknames and local archive/schema labels in this frozen plan (original SHA-256 `cc353b7549850e94e4ecd3353de2069b89d58317334f617b3408d12e2dfec9ac`) have been replaced with generic placeholders. All hypotheses, thresholds, formulas and change-log entries are identical.


> エントリ種別: `analysis`（事前登録の案）。計画：[../paper/national_plan.md](../paper/national_plan.md)。関東の S1：[2026-10-25_p1_s1_preregistration.md](2026-10-25_p1_s1_preregistration.md)。全国の S1：[2026-11-24_national_s1_preregistration.md](2026-11-24_national_s1_preregistration.md)。
> 中部地方整備局の 11 事務所の定期点検データベース（`data/chubu_archive`。関東地方整備局と同じ研究利用条件で提供されたデータベースで、写真の原本を含む）。
> このファイルを確定するまで、中部の写真の答えは 1 つも作らず、この解析の量は 1 つも計算しない。これまでに見たのは記録だけで、評価者の答えは 1 つもない。見た記録は次のとおり。
> - 記録の数（橋、点検の年度、写真の区分ごとの行数。抽出の統計には記録された変化の割合も含まれる）
> - 写す写真を決めるための数
> - 確定の前の記録の確かめ（[record_checks](measurements/chubu/record_checks.json)：写真を共有する損傷、登録との重なり、前回の写真のフォルダー、種類ごとの記録された変化の数）
>
> 確定の後の変更は、末尾の変更履歴にだけ書く。

## 1. 問い

- **C-S1（主）**：関東の S1 と同じ評価者・同じ量・同じ検定で、記録された変化が写真の変化に沿うかを、評価者が一度も学習していない地域（中部）で確かめる。中部は bureau database の写真の原本を使うので、画像の経路は関東と同じである（全国の S1 は PDF に埋め込まれた写真）。
- **C-M（記述）**：評価者が学習していない地域の写真で、損傷の種類と程度をどれだけ読めるか。関東の test-ID と同じ量を出す。

## 2. データ

- **記録**：中部の bureau database を、関東と同じ抽出（`s_20261009_inspection_vlm_extract.py --data-root`）で読む。1,217 橋。点検は 2024 年度（1,204 橋）、前回は 2019〜2021 年度。
- **写す写真**（結果を見る前に決めた。`s_20261127_chubu_photo_selection.py`、[selection](measurements/chubu/selection.json)、一覧の sha256 は [selection_sha256](measurements/chubu/selection_sha256.json)）：
  - 両方の周期に写真がある損傷 8,970（644 橋）の、今回と前回の写真すべて（28,641 枚）
  - 今回の写真が 2 枚以上ある損傷（前回の写真のないもの）から、塩つきの順で 4,000 損傷の写真（10,250 枚。雑音の床）
  - すべての今回の写真（259,584 枚）から、塩つきの順で 5,000 枚（C-M。上の 2 つと重なるものを含む。関東の test-ID が単位のすべての写真を持つのに合わせた）
  - 計 43,366 枚。最初の案で残りの写真から抜いた分を含め、43,891 枚を 作業ストレージへ写した。抜き取りを全体からに直した後の 43,366 枚は、すべて写した中にある。写真は Mac、Miyabi、研究室の計算機の中だけに置き、外に出さない。
- **写真と記録の結び付け**：写した写真がある状態で抽出をやり直し（実際のフォルダーで探す）、写した写真の記録だけを使う。写す写真を決めたときの記録（一覧で結んだもの）は `chubu_v1_listing` に残す。
- **記録の規則と組**：関東と同じコードで作る。
  - 写真ごとの記録の規則（G1、G3、G4、点検の期間から 400 日。`inspection_vlm golds`）。
  - 重複の写真のまとまり（`dedup`）。重複は写した写真の中だけで探す。
  - 周期をまたぐ組と同じ点検の 2 枚（`inspection_pairs build`）。両方の周期の写真がある損傷は、今回と前回の写真をすべて写したので、関東の規則がそのまま当たる。
  - 前回の写真の行（`inspection_pairs export`）。写真は 1,280 px 以下にして使う（`cache`）。
- **共有の写真**：組の程度（g1、g0）は、関東と同じく写真ごとの gold（その写真で最も重い、規則を満たす行）から取る。1 枚の写真に複数の損傷の行があると、別の損傷の程度が入る。記録だけで数えた結果は次のとおりで、関東と同じ作りを主にする。
  - 中部：両方の周期の写真がある 7,720 損傷のうち 1（記録の変化の区分は変わらない）
  - 関東の半分 B：3,541 のうち 1
  - 感度分析として、自分の行の程度が gold と違う損傷を除いた量も出す。
- **雑音の床**：同じ点検の 2 枚は、今回の写真をすべて写した損傷（両方の周期の損傷と、選んだ 4,000 損傷）だけで作る。
- **監査が読む組**（`s_20261127_chubu_pairs_main.py` → `chubu_v1/pairs_main`）：`inspection_pairs build` の組から毎回作り直す。雑音の床を上のとおりに限り、次の重なりの写真を含む損傷を除く。
- **現場の単位**：関東の分割と同じ規則で作る（同じ事務所で名前の語幹が同じ橋、300 m 以内の橋、重複の写真でつながる橋）。
  - 300 m の規則は、写真を写していない橋も含めたカルテのすべての橋（1,217、座標はすべて 10 進法の度）で当てる。
  - 中部の写真はすべて `test_region` とし、すべての単位が確認用（`inspection_vlm split --held-out-region`）。
- **関東の学習の写真との重なり**：中部の今回の写真のうち、関東の学習用の写真と差分ハッシュ（横と縦）がどちらも 4 ビット以内のもの（または同じバイト）を数える（`s_20261127_chubu_leak_check.py`、`dedup` の直後）。
  - そのような写真を今回の写真に持つ損傷は、周期をまたぐ組からも同じ点検の 2 枚からも除く。C-M の行からも除く。数を報告する。
- **全国の予測の登録との重なり**：
  - 預けた中部の 150 橋は、すべてこの bureau database にある。写した損傷のうち 1,383（周期をまたぐ損傷 919、雑音の床 464）がその上にある。
  - 全国の S1 は、同じ橋の 2024 年度の写真を PDF から読む。この 150 橋について、二つの研究は独立でない。
  - 感度分析として、この 150 橋を除いた C-S1 の量も出す（`s_20261127_chubu_sensitivity_pairs.py`。橋が 1 つも合わなければ止まる）。
  - 二つの事前登録は、どちらの監査を回すよりも前に確定する（全国の S1 は 11/25 に確定済み）。
- **半分**：分けない（`cgm_ml.eval.audit --all-units`。この形で確認用でない組があれば監査は止まる）。

## 3. 評価者と量

- **評価者**：E7（主）と E14（頑健性）。関東の答え（S1 の半分 B と test-ID）を出したのと同じ Miyabi のまとめた重み（`runs/e7-azure/merged`、`runs/e14-grpo/merged-600`）。NAS の写しのファイル一覧の sha256 は E7 が 7c0c27f6…、E14 が 3666fe33…。
- **設定**：関東と同じ。
  - `batch_infer.pbs`、BF16、貪欲法 1 本と温度 1 のサンプル 8 本、最大 256 トークン、seed 0。
  - プロンプトの照合は関東の P1-W1 と同じ設定で行い、parity=ok のものだけを使う。differ なら答えは使わず、直して推論し直し、変更履歴に書く。
- **再現の確かめ**：
  - 今回の写真のジョブにも前回の写真のジョブにも、関東の P1-W1 と同じ再現用の 500 行（関東の今回の写真）を加える（`s_20261127_chubu_check_rows.py` → 各フォルダーの `rows_all.jsonl`）。
  - 貪欲法のジョブ：（種類, 程度）が関東のもとの評価の答えと 97% 以上同じでなければ、中部の答えは使わない（`cgm_ml.eval.check_rows`。答えがないものと読めないものは「違う」と数える）。止めて原因を調べ、変更履歴に書く（P1-W1 では E7 99.2%、E14 98.6%）。
  - サンプルのジョブ：温度 1 のサンプルは同じ答えになるとは限らないので、線は設けない。8 本の中で最も多い（種類, 程度）が関東のもとの 8 本と同じ行の割合を、記述として出す（`check_rows --samples`）。
- **確定の守り**：監査と C-M の入力を書くスクリプト（`pairs_main`、抜き取りの行、再現用の行、感度分析）は、[final.json](measurements/chubu/final.json) にある、この文書とコードの sha256 と同じでなければ動かない（`s_20261127_chubu_gate.py`）。
- **行**：今回の写真は `export/test_region/rows_all.jsonl`、前回の写真は `export/pairs_previous/rows_all.jsonl`（中部の行の後ろに再現用の 500 行）。中部の行は設定 PM で、関東の評価の行と同じ関数で作る。ジョブの件数（WORK）は `rows_all.jsonl` の行数にする。
- **量**：`cgm_ml.eval.audit` のまま（関東の S1 と同じ）。区間は現場の単位で cluster bootstrap（B = 10,000、seed 0）。今のコードは、関東の半分 B の確定した値 226 個を E7・E14 ともそのまま再現した（[kanto_half_b_rerun](measurements/chubu/kanto_half_b_rerun.json)）。
- **実行**：
  - 最初に最後まで終わった実行の答えを使う。止まった実行は続きから再開する。
  - すべての行に答えがあることを確かめてから、答えのファイルの sha256 を、監査の前に commit する。
  - 監査の設定は `ml/configs/audit_chubu.yaml`。

```
cd ml && PYTHONPATH=src:../alg uv run --group analysis python -m cgm_ml.eval.audit \
    --config configs/audit_chubu.yaml --pairs ../data/derived/inspection_vlm/chubu_v1/pairs_main \
    --all-units --n-boot 10000 --out ../docs/research/measurements/chubu/audit
```

## 4. 検定（C-S1、E7）

判定は `cgm_ml.eval.audit.decide` の出力をそのまま使う（関東の半分 B で、手で出した判定と同じになることを確かめた）。

- **C-S1-H1（前提、陽性対照）**：補修が見える（改善と据え置きの AUROC、下向き、p_above < 0.05）。満たさなければ、H2〜H4 は解釈しない。
- **C-S1-H2**：コンクリートのひびわれ（種類 `ひびわれ`。`床版ひびわれ` は含めない）の悪化の記録が、写真で見分けられる（AUROC > 0.5）。
- **C-S1-H3**：悪化の記録が全体として写真で見分けられる。悪化の記録が最も多い現場の単位を除いた AUROC > 0.5（数が同じならハッシュの小さい方を除く）。
- **C-S1-H4**：腐食（種類 `腐食`）の悪化の記録が、写真で見分けられる（AUROC > 0.5）。
- H2〜H4 は Holm の補正をかけ、α = 0.05 で判定する。悪化の記録が 15 件未満の種類の検定は判定しない。15 件は、答えが読めない損傷を除いた後に数える。記録だけでは、ひびわれの悪化 135、腐食の悪化 344 で、どちらも判定される見込み。

## 5. 記述だけ

- **C-S1**：
  - 種類別の表（悪化 15 件以上）
  - 周期の差、雑音の床、向き
  - 現場 × 種類の固まり（ハッシュのまま）
  - E14 での同じ量
  - 感度分析：事務所を cluster にした bootstrap、預けた 150 橋を除いたもの、共有の写真で程度が入れ替わる損傷を除いたもの
  - 関東の半分 B との差：H1〜H4 の量の点推定の差（中部 − 関東）。区間はつけない。
- **C-M**：
  - 抜き取った 5,000 枚の行（`export/test_region/rows_sample.jsonl`、`s_20261127_chubu_sample_rows.py`）で、OES の test-ID の表と同じ量を同じコードで出す（`cgm_ml.eval.progress`、設定 `ml/configs/progress_chubu.yaml`、B = 2,000）。
  - 量：種類（`type_accuracy`、`family_accuracy`）、程度（`degree_qwk`、`degree_within_one`）、重大な損傷の見落とし（`severe_undercall_rate`）、損傷なしの写真での誤った警報（`false_alarm_rate`）。どれも貪欲法の答えで出し、区間は現場の単位の cluster bootstrap。
  - サンプルを使う選択の動作点 k は、関東の値（E7 は 2、E14 は 1）に固定し、中部では選ばない。
  - 関東の test-ID の値と並べる（E7：種類 0.806、QWK 0.733、誤った警報 0.100、重大の見落とし 0.263。[metrics](measurements/oes2027_progress/test_id/metrics.json)）。差の検定はしない。
- **PDF と bureau database の比べ**（記述、二つの監査の後）：預けた 150 橋で、全国の S1（PDF の写真）と C-S1（bureau database の写真）の両方に入った損傷を、関東の照合と同じ方法（写真番号）で結び、同じ損傷での量の違いを出す。
  - 全国の S1 の答えは gpu48_node の FP8、C-S1 の答えは Miyabi の BF16 なので、この違いには画像の経路と精度の違いが混じる。
  - 画像の経路だけの大きさは、全国の S1 の関東の比較（gpu48_node で両方の写真）で見る。

## 6. 読み方と書き方

- H1 が支持 → 関東で学んだ評価者は、学習していない地域の写真でも補修を見分ける。H2〜H4 は関東と同じ読み方をする。
- 関東との違いは、地域の違い（記録の付け方、撮影、劣化）のどれかで、この解析だけでは分けない。中部では記録された改善の割合が関東より高い（記録だけで 34% 対 8%）。これも記録の付け方の違いとして書く。
- 預けた 150 橋の上では全国の S1 と独立でないので、二つを独立の再現として数えない。
- 点検員の誤りとは書かない。事務所の名前を出さず、順位も付けない。写真は論文に載せない。外に出す前に全先生に確かめる。

## 7. 実行の順番

1. この文書を確定する（commit）。
2. gpu48_node で、次を順に行う。データセットの段は、どれも `--root ../data/derived/inspection_vlm/chubu_v1` を付ける（付け忘れると関東の作業場所に書くため）。
   1. 抽出のやり直し（`s_20261009_inspection_vlm_extract.py --data-root <chubu_archive> --out <chubu_v1>`。一覧は使わない）
   2. `python -m cgm_ml.datasets.inspection_vlm golds`
   3. `python -m cgm_ml.datasets.inspection_vlm dedup --photo-root <chubu_archive>`
   4. `s_20261127_chubu_leak_check.py`
   5. `python -m cgm_ml.datasets.inspection_vlm split --held-out-region`
   6. `python -m cgm_ml.datasets.inspection_vlm cache --photo-root <chubu_archive>`
   7. `python -m cgm_ml.datasets.inspection_vlm export`
   8. `python -m cgm_ml.datasets.inspection_pairs build`
   9. `python -m cgm_ml.datasets.inspection_pairs cache --archive <chubu_archive>`
   10. `python -m cgm_ml.datasets.inspection_pairs export`
   11. `s_20261127_chubu_pairs_main.py`、`s_20261127_chubu_sample_rows.py`、`s_20261127_chubu_check_rows.py`、`s_20261127_chubu_sensitivity_pairs.py`
3. `rows_all.jsonl` とそれが指すすべての写真を shards にまとめ（`python -m cgm_ml.datasets.pack_rows`、SHA256SUMS つき）、Miyabi に送る。E7 と E14 の推論を行う（regular-g、各 1 ノード、今回と前回の写真のそれぞれに貪欲法とサンプル。トークンの上限を確かめ、使った数を報告する）。
4. 答えを集め、次の 3 つを確かめてから、答えのファイルの sha256 を commit する。
   - すべての行に答えがあること
   - プロンプトの照合が parity=ok であること
   - 再現の確かめを通ること（`cgm_ml.eval.check_rows`）
5. 監査の直前に、この文書とコードが final.json と同じことを確かめる（`s_20261127_chubu_gate.py` をコマンドとして回す）。
6. 監査を 1 回だけ回す（上の主の監査と、`--pairs` を `pairs_without_registry`、`pairs_without_shared` にした感度分析の 2 つ）。C-M（`cgm_ml.eval.progress --config configs/progress_chubu.yaml`）も 1 回だけ回し、すべて報告する。

## 変更履歴

- 2026-11-27（確定の前）：新しい読み手のレビューを受けて直した。
  - C-M の抜き取りを、すべての今回の写真からにした。
  - 共有の写真と全国の登録との重なりを、記録だけで数えた。
  - 雑音の床を、写真をすべて写した損傷に限った。
  - 300 m の規則をカルテのすべての橋で当てるようにした。
  - C-M の k を関東の値に固定した。
  - 再現の確かめと、照合が合わないときの扱いを決めた。
  - 関東の学習の写真との重なりを確かめることにした。
  - 実行のコマンドを 1 段ずつに直した。
- 2026-11-27（確定の前、同じ読み手の 2 回目）：
  - 関東の学習の写真と重なる写真の除き方をコードにし（`pairs_main`、抜き取りの行）、重複の確かめの直後に回すことにした。
  - 再現用の行を前回の写真のジョブにも入れ、行を作るコードと 97% の判定のコードを書いた。
  - PDF と bureau database の比べに精度の違いが混じることを書いた。
  - 感度分析のコマンドを実行の順番に入れた。
  - この文書とコードを final.json で固定することにした。
- 2026-11-27（確定の前、同じ読み手の 3 回目）：97% の線は貪欲法のジョブに当て、サンプルのジョブは記述にした。監査の直前にも固定を確かめることにし、分析のコードと設定を final.json に入れた。ジョブの件数と shards を `rows_all.jsonl` から作ることにした。
