# 2026-10-25 — S2 の事前登録：前回の写真は、5 年後に重大な程度へ進む損傷を、記録以上に予告するか

> **Public release note**: Internal cluster node nicknames and local archive/schema labels in this frozen plan (original SHA-256 `9f5aea717e132cf02df8a1af8e091aff0501a36d53981c5322b8c6859b4d3496`) have been replaced with generic placeholders. All hypotheses, thresholds, formulas and change-log entries are identical.


> エントリ種別: `analysis`（事前登録）。計画: [../paper/p1_plan.md](../paper/p1_plan.md) の S2（柱 E）
> このファイルを commit した時点で、確認用の現場（confirm）の結果（どのモデルの予測の当たり外れも）は一度も計算していない。確認用の現場の写真の埋め込みは計算中か計算済みだが、埋め込みは結果を含まない。確認用の現場の記録の件数（程度の変化の 3 区分の数）だけはデータカードに出している。
> 変更はこのファイルの末尾の変更履歴にだけ書く。

## 1. 探索（学習用の現場、fit）で分かったこと

`cgm_ml.eval.forecast`（site-grouped 5-fold、L2 ロジスティック C=1、SigLIP 2 の埋め込みの主成分）。記録は [measurements/p1_forecast/fit_siglip2/forecast.json](measurements/p1_forecast/fit_siglip2/forecast.json)。

| 結果 | 損傷 | 事象 | 記録だけ | ＋写真（主成分 32） | 差（AUROC） |
|---|---|---|---|---|---|
| 悪化（worse） | 3,834 | 217 | 0.840 | 0.844 | +0.005 [−0.013, +0.022] |
| 重大へ（to_severe） | 2,207 | 135 | 0.789 | 0.821 | +0.032 [+0.001, +0.067] |

- 重大へ：log loss −0.016 [−0.036, −0.001]、Brier −0.006 [−0.012, −0.002]。埋め込みから程度を読む探り（ridge）を足しただけのモデルとの差でも +0.033 [+0.001, +0.068]。
- 主成分の数への感度（重大への AUROC）：16 個 0.828、32 個 0.821、64 個 0.789（事象 135 件に対して次元が多すぎると消える）。
- 悪化（全体）には写真の効果が見えなかった。

## 2. 確認の検定（確認用の現場、confirm）

- **母集団**：confirm の現場の周期をまたぐ損傷（`inspection_pairs`、8,222）のうち、前回に損傷があり（a でない）、種類の段階の最上位でなく、前回が重大でないもの。
- **結果**：次の点検の記録が重大（`severe1`）。
- **モデル**（`cgm_ml.eval.forecast`、このファイルと同じ commit のコード）：
  - records：前回の程度（種類ごとの位置）、種類、部材、材料、事務所、橋齢、塩害地域、橋の種別、緊急輸送道路、健全性、写真の間隔（`Records`、L2 ロジスティック C=1）。
  - records+photo：records に、前回の写真の SigLIP 2（google/siglip2-so400m-patch14-384、Mac の mps で float16）の埋め込み（前回の写真が複数なら平均）の主成分 **16 個**（学習用の fold だけで当てはめ、標準化）と、埋め込みから程度を読む探り（ridge、α=10、学習用の fold の今回の写真と記録で当てはめ）を足す。
- **検証**：confirm の現場の中で、現場単位の 5 分割（StratifiedGroupKFold、shuffle、random_state 0）。fold の外の予測だけを使う。
- **主の検定 S2-H1**：log loss の差（records+photo − records）を、現場単位の対応のある cluster bootstrap（B = 10,000、seed 0）で推定し、**95% 区間がすべて 0 より下なら支持**。
- **副の検定**：
  - S2-H2：AUROC の差の 95% 区間がすべて 0 より上。
  - S2-H3（Miyabi の波 P1-W1 の出力が届いた後）：records+state+photo − records+state の log loss の差の 95% 区間がすべて 0 より下。state は E7 が前回の写真に答えた貪欲法と 8 本のサンプルの「見えた重さ」（`cgm_ml.eval.audit.visible_severity`）。写真が、学習済み VLM の読む状態を超えた先の情報を持つかを問う。
- **記述だけ**：悪化（worse）の結果、主成分 32 個での結果（探索のときの既定）、records+photo_grade。
- **読み方**：
  - H1 と H3 が支持 → 前回の写真は、記録と、その時点の状態（VLM の読み）を超えて、5 年後の重大化を予告する。
  - H1 だけ支持 → 写真は記録の粗さや誤りを補うが、VLM の読む状態を超えた先の情報は示せない。
  - H1 が不支持 → 確認用の現場では、写真が記録以上に重大化を予告するとは言えない。探索の結果は過学習だった可能性がある。
- 結果がどうであれ、すべて報告する。

## 3. 実行

```
cd ml && PYTHONPATH=src:../alg uv run --group analysis python -m cgm_ml.eval.forecast \
    --confirmatory --pairs ../data/derived/inspection_vlm/v1/pairs/cross.jsonl.gz \
    --embeddings ../data/derived/inspection_vlm/v1/pairs/siglip2_cross_confirm.npz \
    --components 16 --n-boot 10000 --outcomes to_severe worse \
    --out ../docs/research/measurements/p1_forecast/confirm_siglip2
```

S2-H3 は同じコマンドに `--state-config configs/audit.yaml --state-rater E7` を足して、P1-W1 の出力が届いた後に 1 回だけ回す。

## 変更履歴

（なし）
