# 2026-11-22 — S7・S8 の事前登録：記録された変化の現場ごとの違いと、記録の引き継ぎ（confirm）

> **Public release note**: Internal cluster node nicknames and local archive/schema labels in this frozen plan (original SHA-256 `8bca86529631de79e6614e3c4d4a9ccde06c32ff45dd5822decb5bde48dd2fd4`) have been replaced with generic placeholders. All hypotheses, thresholds, formulas and change-log entries are identical.


> エントリ種別: `analysis`（事前登録）。計画: [../paper/national_plan.md](../paper/national_plan.md) の 0-3（S7）・0-4（S8）。確認に使うコードは commit 197f7e8（`ml/src/cgm_ml/eval/{panel_forecast,inherit,inherit_link}.py`）。
> このファイルを commit した時点で、confirm の橋では、S7 の予測の当たり外れ、S8 の一致の割合、両者の関係のどの量も一度も計算していない。例外と準備は次の 4 つである。
> 1. S8 の帰結の探索で、confirm の半分 A の写真のペアがある損傷（1,922）について、測定値の群の数（数字まで同じ 793、大きく 239、小さく 381、それ以外 398、悪化 111）を見た。
> 2. S1 の確認（10/25）で、半分 B の写真の見えた変化を記録の変化ごとに計算した。S1 は両方の半分で、悪化の記録が集まる現場 × 種類の固まりも数えている（半分 A の 1 現場に、鋼の亀裂の c → e が 60 件ある）。
> 3. 準備として、fit の橋で学習したモデルで confirm のキーを予測した。
>    - 実行の記録：onprem_k8s の gpu_node、ジョブ cgm-script-conf-blind-6662064000、commit 0c8bc32（作業ツリーには、この分析と関係のないユーザーの変更が残っていた。panel_forecast.py はそれ以降も e7eee4c で出所の記録を足しただけ）。
>    - confirm の結果はファイルに書かなかった（`--omit-outcomes`、[train_on_fit.json](measurements/p1_panel_forecast/confirm_blind/train_on_fit.json)）。予測の中では、程度が a〜e のキーを残すためだけに結果の関数を呼んでいる。
>    - その予測と値のキーの数から、対象の現場を数えた（[count_v2.json](measurements/p1_inherit_link/confirm_blind/count_v2.json)）。数え上げが読むのは、値の有無、畳まれた行かどうか、コード 98 かどうか、予測のキーの集合、期待の事象の数だけで、結果も一致も程度の変化も読まない。
>    - 悪化は 43 現場（数字 2 つ以上）と 48 現場（すべての値）、新しい損傷は 70 と 86。半分 B だけでは悪化 17 現場。
>    - **この予測のファイルを、そのまま期待として使う**（sha256：悪化 `1c95ac39ece50e0bf0378785ba3bf030d76d47a53ec3d1b7c364c56e46e97e05`、新しい損傷 `5058553cead192690deaac0cfc303aa18cc1cdfcca01d441fe880a3c7fa98311`、パネル `1ccf6ee9a98a693200cca0bbec3d4529c036242b3b2b54e57496b429531afbb5`）。
> 4. 下書きを、記録を見ていない別の読み手（エージェント）に 2 回読ませた。指摘を受けて次の点を直し、直した定義で fit を回し直した（下の 1）。
>    - 結果のキーの選び方（後の点検の情報で選ばない）と、畳まれた行・コード 98 の扱い
>    - 引き継ぎの数え方
>    - 判定（並べ替え検定）と多重性
>    - 検出力の見積もり
>    - 期待の取り方（結果を見ない予測をそのまま使い、結果はパネルから計算する）
>    - 読み方
> 変更はこのファイルの末尾の変更履歴にだけ書く。

## 1. 探索（fit の 215 橋）で分かったこと

直した定義（下の 2）での値である（[S7 v2](2026-11-22_p1_s7_v2_exploration.md)、[S8](2026-11-22_p1_s8_exploration.md)、[S7 × S8](2026-11-22_p1_s7s8_link_exploration.md)、[link_table.json](measurements/p1_inherit_link/fit_v3/link_table.json)、[link_physical_recal.json](measurements/p1_inherit_link/fit_v3/link_physical_recal.json)、[inherit.json（現場単位）](measurements/p1_inherit/fit_unit/inherit.json)）。

- **S7**：遷移表（種類・部材・前回の程度）の fold の外の予測からの、同じ事務所の中の現場のずれ（ロジットの SD）は、悪化で 1.19（1.01〜1.41）、新しい損傷で 0.82（0.72〜0.95）。
- **S8**：両方の周期に測定値があるキーの 54.9% が数字まで同じ。同じ層（橋 × 種類 × 単位）で数えた偶然の水準は 17.2% で、差は +38.2 ポイント（33.0〜43.5、現場単位の bootstrap）。数字が 2 つ以上の値でも 58.8% 対 17.4%。事務所の一致の割合は 3〜70%（9 事務所、事務所の名札の並べ替えの p = 0.0005）。
- **S7 × S8**（42 現場）：
  - 悪化について、数字 2 つ以上・程度不変の引き継ぎ 0.1 あたりのオッズ比は 0.70（0.60〜0.86）で、事務所の中での並べ替えの片側 p = 0.002 だった。現場単位の回帰の係数は −0.27（p = 0.015）、1 現場ずつ除いた範囲は 0.67〜0.75。
  - 豊かなモデルの期待では 0.74（0.67〜0.91、p = 0.002）。
  - 新しい損傷では 0.82（0.74〜0.98、p = 0.01）。

## 2. 母集団と定義

- 要素パネル v1（[カード](measurements/20261122_element_panel_v1/card.md)）の confirm の橋のうち、`key_coverage >= 0.8` の橋。
- **S7** と **S7 × S8** は confirm のすべての現場単位を使う。**S8** は半分 B だけを使う（`cgm_ml.eval.audit.half`）。上の例外 1 のため。
- **S7 × S8 の定義**（`cgm_ml.eval.inherit_link`、既定の値）：
  - **引き継ぎ（主）**：両方の周期に数字が 2 つ以上の測定値があり、程度が同じキーのうち、数字まで同じ割合（現場ごと）。どちらかの周期で畳まれた行かコード 98 からの補いのキーは数えない。
  - **結果のキー**：前回の周期に測定値がないキー。前回の周期で畳まれた行かコード 98 からの補いのキーだけを除く。2024 年の側で畳まれた行やコード 98（程度 a）のキーは、O にも E にも残す。引き継ぎのキーとは重ならない。
  - **結果**：パネルから `panel_forecast.outcome` で計算する。
  - **期待**：上の準備 3 の、fit で学習したモデルの予測のファイル（遷移表、豊かなモデル）。sha256 が上と違えば止める。
  - **対象の現場**：値のキー（数字 2 つ以上、両方の周期）が 20 以上、遷移表の期待の事象が 5 以上（結果を見ない量だけで決める）。L-H1〜L-H3 は同じ集合を使う（`--eligibility-expectation table`）。
  - **事務所**：現場の事務所は、そのキーの最も多い事務所。対象の現場が 2 つ未満の事務所は、キー単位のモデルから外す。test-OOD の事務所（11・12）も同じ規則で入る。
- 効果は引き継ぎ 0.1 あたりで表す（SD あたりは標本で変わるので記述だけ）。

## 3. 確認の検定

### S7（記録された変化の現場ごとの違い、confirm のすべての現場）

- `cgm_ml.eval.panel_forecast --confirmatory`（現場単位の 5 分割、seed 0）。事務所を入れたモデル（context）は使わない。
- **S7-H1**：悪化について、遷移表の fold の外の予測を offset にしたときの、同じ事務所の中の現場のランダム切片の SD のプロファイル尤度の 95% 区間の下限が 0.5 より大きい（0.5 は、2.5 と 97.5 パーセンタイルの現場でオッズが約 7 倍違う大きさ）。
- **S7-H2**：新しい損傷について同じ。
- H1・H2 はそれぞれ単独で判定する。fit の下限（1.01 と 0.72）から見て通る見込みが高い、大きな効果の再現の確認である。
- 感度：較正後の遷移表（table_recal）を offset にした同じ量。
- 記述だけ：AUROC・対数損失・較正の差と計画の合格の条件（`pass_marks`）。計画のゲート 0 の S7 の判断には、新しい損傷の `physical_recal_minus_table_recal` の `pass_marks` を使う。悪化は記述だけ。

### S8（記録の引き継ぎ、半分 B、現場単位の bootstrap）

- `cgm_ml.eval.inherit --confirmatory --half B --cluster unit`。
- **S8-H1**：両方の周期に測定値があるキーで、同じ層の中の「一致の割合 − 偶然の水準」の 95% 区間（現場単位の bootstrap、1,000 回、seed 0）の下限が 0 より大きい。
- **S8-H2**：数字が 2 つ以上の値で同じ。
- **S8-H3**：事務所の一致の割合の違いが、現場の違いを超える。事務所の名札を現場の間で並べ替えた検定（2,000 回、現場が 2 つ以上の事務所）の片側 p が 0.025 未満。
- 計画の S8 の条件（一致 50% 以上、200 キー以上の事務所の幅 30 ポイント以上）は点の値で判断して報告する。満たさなければ、計画の進捗の表に書く。
- 記述だけ：程度の一致、程度と判定要因の一致、種類別の表と種類の中の事務所の幅。S8 の帰結（写真）は、この登録では計算しない。

### S7 × S8（引き継ぎと、別のキーで記録された悪化、confirm のすべての現場）

- `cgm_ml.eval.inherit_link --confirmatory`。期待は準備 3 の予測のファイル、結果はパネル。
- **主の検定 L-H1**：悪化について、引き継ぎ 0.1 あたりのキー単位の係数（遷移表の期待、事務所の固定効果）が負。
  - 判定：事務所の中で引き継ぎを現場の間で並べ替えた検定（2,000 回、seed 0、当てはめに失敗した回は極端の側に数える）の片側 p が **0.025 未満**なら支持。
  - 区間：事務所の中で現場を引き直す bootstrap（1,000 回）。
- **副の検定**（L-H1 が支持されたときだけ判定し、Holm で片側 0.025）：
  - L-H2：L-H1 と同じ量を、豊かなモデル（physical_recal）の期待で。
  - L-H3：現場単位の回帰（log((O+0.5)/(E+0.5)) を引き継ぎと事務所で、E の重み）の係数が負。同じ並べ替えの p。
- 対象の現場が 20 未満、またはキー単位のモデルの現場が 20 未満なら、判定せず記述だけにする（準備の数え上げでは 43 現場）。
- **記述だけ**：
  - 新しい損傷
  - ほかの引き継ぎの数え方
  - 現場をまたぐ相関と事務所の中の順位相関
  - 1 現場ずつ除いた範囲と、モデルの中で事象の最も多い現場を除いた値
  - 事務所 11・12 を除いた値
  - 半分 B だけの値
  - 古い規則（`--outcome-keys either --keep-folded`）の値

## 4. 検出力と読み方

- **検出力**：対象は 43 現場（準備の数え上げ）。fit の区間から、係数の標準誤差は 0.1 あたり約 0.09 で、片側 0.025・検出力 80% で見つけられるのはオッズ比で 0.1 あたり約 0.78 まで。fit の 0.70 は、探った 8 通り（2 つの期待 × 4 つの数え方）のうち強いほうなので、confirm では小さく出ると見込む。
- **L-H1 の読み方**（p は並べ替え、区間は bootstrap）：
  - 支持（p < 0.025）：数字を引き継ぐ現場ほど、別のキーで悪化が記録されにくい。
  - 同じ向きで弱い（p ≥ 0.025 で、区間が 1 より下）：向きは同じだが、主の判定には届かない。
  - 決まらない（p ≥ 0.025 で、区間が 1 と fit の 0.70 の両方を含む）：confirm の大きさでは判断できない。
  - 再現しない（p ≥ 0.025 で、区間が 1 を含み 0.70 を含まない）：fit の関係は confirm で再現しなかった。
- **副の検定の読み方**：
  - L-H1 が支持で L-H2 が不支持なら、関係が橋の属性と周りの記録を入れた期待でも残るとは示せなかった。
  - L-H3 が不支持なら、関係は現場単位では確かめられなかった（1 現場ずつ除いた範囲を見る）。
- **何が言えないか**：
  - 記録だけでは、「前回の記録を前に送る付け方」と「損傷が本当に落ち着いている（またはそう判断された）現場」を分けられない。
  - 数字 2 つ以上の値でも、同じ層での偶然の水準は 17% で、偶然の一致はまれではない（剥離・鉄筋露出の寸法だけは 1%）。
  - 関係は、仕組みを決めない関連として書く。
- **S7・S8 の読み方**：
  - S7-H1・H2 が不支持なら、記録された変化の現場ごとの違いは、confirm では fit ほど大きくない。
  - S8-H3 は、事務所によって記録の一致の割合が違うことを示すだけで、それが記録の付け方によることは示さない。事務所ごとに損傷の種類の構成が違い、偶然の水準も種類で 1〜53% と違うためである。種類の中の事務所の幅を合わせて読む。
- **見出しと補正**：見出しの候補は S7-H1 と L-H1。S7、S8、S7 × S8 の間では多重性の補正をしない（別の問いとして報告する）。
- **書き方**：点検員の誤りとは書かない。現場も事務所も名前を出さず、順位も付けない。外に出す前に全先生に確かめる。結果がどうであれ、すべて報告する。

## 5. 失敗したときの決まり

- 較正後のモデルの当てはめが失敗したら、そのモデルは自動で外れる（`failed_models` に残る）。それを使う検定は判定しない。seed は変えない。
- L-H1〜L-H3 の観測値のキー単位の当てはめが収束しなければ（`converged` が偽）、その検定は判定しない。
- 計算機の故障などでジョブが落ちたときだけ、同じ commit と同じ入力で回し直す。結果を見た後の回し直しはしない。
- 出力の `provenance` に、入力の sha256（パネル、予測）、SALT の digest、コードの sha256 を残す（3 つのモジュールとも）。

## 6. 実行（onprem_k8s の gpu48_node、`render_jobs.py script --project ml`）

```
P=../data/derived/inspection_vlm/v1; M=../docs/research/measurements; B=$P/s7_predictions_confirm_blind
H="worse=1c95ac39ece50e0bf0378785ba3bf030d76d47a53ec3d1b7c364c56e46e97e05 new=5058553cead192690deaac0cfc303aa18cc1cdfcca01d441fe880a3c7fa98311"
python -m cgm_ml.eval.panel_forecast --confirmatory --name unit.json --out $M/p1_panel_forecast/confirm \
    --models table table_recal context_no_office physical physical_recal \
    --compare physical_recal:table_recal --heterogeneity table table_recal
python -m cgm_ml.eval.inherit --confirmatory --half B --cluster unit --out $M/p1_inherit/confirm_half_b
python -m cgm_ml.eval.inherit_link --confirmatory --predictions $B --predictions-sha256 $H --expectation table \
    --n-perm 2000 --n-boot-or 1000 --drop-offices 11 12 --out $M/p1_inherit_link/confirm
python -m cgm_ml.eval.inherit_link --confirmatory --predictions $B --predictions-sha256 $H --expectation physical_recal \
    --eligibility-expectation table --n-perm 2000 --n-boot-or 1000 --out $M/p1_inherit_link/confirm
python -m cgm_ml.eval.inherit_link --confirmatory --half B --predictions $B --predictions-sha256 $H --expectation table \
    --name link_table_half_b.json --out $M/p1_inherit_link/confirm
python -m cgm_ml.eval.inherit_link --confirmatory --predictions $B --predictions-sha256 $H --expectation table \
    --outcome-keys either --keep-folded --name link_table_old_rule.json --out $M/p1_inherit_link/confirm
```

## 変更履歴

- 2026-11-22（実行中）：§6 の 6 本のうち 4 本（S8、L-H2、半分 B、古い規則）を cpu_node_2 と cpu_node に置いたところ、ジョブの中のノードの確認（gpu48_node か gpu_node だけを受け付ける）で、データを読む前に止まった。§5 の決まりどおり、同じ commit（197f7e8）と同じ入力で gpu48_node で回し直した。S7 と L-H1 は最初から gpu48_node で動いた。確認のスクリプトは fb55ab4 で直した。
