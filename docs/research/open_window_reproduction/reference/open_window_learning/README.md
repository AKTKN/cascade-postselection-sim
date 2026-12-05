# Open-window neural confidence for surface-code postselection

開いた時間境界の visible syndrome から、所定の終端復号が失敗する確率を学習する実験パッケージです。最終評価は rotated surface code の **d=11**、L=1,2,4,6,8,11、p=0.005 です。結果と数理的定義は `report_ja.md`、再現条件は `docs/protocol.md` にあります。

主な実装は、visible-only CNN、virtual gap を特徴とする residual CNN、hidden-sector 不一致と logical failure の4事象を学ぶ補助head、計算回数を制限した Caliper 比較器、および accept/discard/remeasure の有限状態DPです。元論文の学習済み Cascade/Rapids checkpointを使用したという扱いにはしていません。構造の出典と本実装との差分は `docs/sources.md` と `docs/neural_architecture.md` に記録しています。

## インストールと既存成果物の確認

実験環境は Python3.12、CPU版PyTorchです。実測した依存バージョンは `requirements.lock.txt` にあります。

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -e '.[test]'
.venv/bin/python -m pytest -q
```

配布版には source、学習済みcheckpoint、評価に必要な重み付きsample、CSV、図、seed/provenanceを含めています。再生成可能な全physical shardsと学習用memmap cacheは含めていません。図を再生成する場合は、既存CSVをそのまま使えます。

```bash
.venv/bin/python scripts/replot.py
.venv/bin/python scripts/build_report.py
```

`results/d11_final/performance.csv` が窓長別の比較、`fixed_ler_frontier.csv` が固定LERでの採択率と測定コスト、`results/d11_adaptive_cnn/results.json` が再測定policyの結果です。一次比較はL=2・validation採択率80%で、独立test10M shotsを使います。他の5条件は各3M shotsです。

## Physical dataの再生成

```bash
.venv/bin/python scripts/reproduce_data.py --workers 6 --include-teacher --include-trajectories
```

Main trainは50M、validationは6M、独立window testは25Mです。追加のclosed-gap teacherは600k shots、adaptive用の共通軌跡はtrain1M/valid1M/test3Mです。Physical samplingは20k-shot chunkに分け、ProcessPoolExecutorの空いたworkerへ順次割り当てます。seedはchunkごとに先に決めるため、workerの完了順に依存しません。Stimのversion、chunkサイズ、seedを含む完全なmanifestは `provenance/physical_dataset_manifests.json` にあります。

## 特徴と比較器

Hybridの特徴は、全train failureとLごとに一様抽出した100k successで計算します。評価では全failureとLごとの20k successを保持し、逆抽出確率で物理分布に戻します。

```bash
.venv/bin/python -m openwindow.virtual_prior \
  --roots data/d11_p005_train data/d11_p005_train_extra \
  --output results/d11_virtual_train --negative-shots 100000 --workers 4 --resume

.venv/bin/python -m openwindow.casecontrol \
  --sweep-root data/d11_p005_valid --output results/d11_casecontrol_valid_m30 \
  --seed 2026120501 --require-split valid --workers 4 --max-online-decodes 30 --resume

.venv/bin/python -m openwindow.casecontrol \
  --sweep-root data/d11_p005_test --output results/d11_casecontrol_test_m30 \
  --seed 2026120607 --require-split test --workers 4 --max-online-decodes 30 --resume

.venv/bin/python -m openwindow.extend_casecontrol \
  --old-root results/d11_casecontrol_test_m30 \
  --datasets data/d11_p005_test/L02 data/d11_p005_test_extra/L02 \
  --output results/d11_casecontrol_test_final --seed 2026220610 --workers 4
```

本比較器は論文を基に独立実装したB=18,b=6のCaliper matching-update variantで、online MWPMを30回に制限します。ラベル生成込みで31回です。Root virtual gapはmatching model内で厳密ですが、他のhidden sectorのcostと探索集合には近似があります。根拠、原論文との対照、small-code audit、M32からM30への感度は `docs/caliper_large.md` にあります。Historical M32 filesは実際の33回というmetadataを保存し、最終評価には使用しません。

## 学習

各modelの完全な引数は、そのディレクトリの `training.json` に保存しています。短窓と長窓を同じnetworkで学習し、Lごとのphysical failure priorを使ってclass-balanced samplingを補正します。Actual hidden syndromeは入力されません。

主要なjoint候補は次のコマンドで再学習できます。既存のmodel.ptを上書きしない実装なので、再学習時は新しいoutputを指定してください。

```bash
.venv/bin/python -m openwindow.joint_hybrid_train \
  --train results/d11_virtual_train/L01 results/d11_virtual_train/L02 \
          results/d11_virtual_train/L04 results/d11_virtual_train/L06 \
          results/d11_virtual_train/L08 results/d11_virtual_train/L11 \
  --valid results/d11_casecontrol_valid_m30/L01 results/d11_casecontrol_valid_m30/L02 \
          results/d11_casecontrol_valid_m30/L04 results/d11_casecontrol_valid_m30/L06 \
          results/d11_casecontrol_valid_m30/L08 results/d11_casecontrol_valid_m30/L11 \
  --output results/d11_joint32_retrained --channels 32 --blocks 6 \
  --steps 4500 --batch 512 --infer-batch 1024 --threads 2 \
  --eval-every 750 --mismatch-weight 0.1 --seed 85841027
```

Actual HからM=1{H≠h0(V)}を作る際は、source行・visible・failureを照合したsidecarを保存します。この教師信号の作成には追加復号を使いません。全Hのカテゴリ分布やhidden-bit独立性を仮定するheadではありません。

## モデル固定と独立評価

```bash
.venv/bin/python -m openwindow.large_evaluation \
  --models results/d11_tc16 results/d11_tc32 results/d11_hybrid32 results/d11_joint32 \
  --valid-root results/d11_casecontrol_valid_m30 \
  --test-root results/d11_casecontrol_test_final \
  --output results/d11_final_reproduced --threads 2 --freeze-only

.venv/bin/python -m openwindow.large_evaluation \
  --models results/d11_tc16 results/d11_tc32 results/d11_hybrid32 results/d11_joint32 \
  --valid-root results/d11_casecontrol_valid_m30 \
  --test-root results/d11_casecontrol_test_final \
  --output results/d11_final_reproduced --threads 2 --resume
```

最初のcommandはvalidationのみでarchitecture、calibration、thresholdを固定します。次のcommandはcheckpoint SHAを照合してtestを評価します。採択率の同点は一様ランダム化し、その期待値を集計します。全失敗を保持する二段抽出に対応したpaired bootstrapと、zero-event upper boundを使います。未見syndromeの監査は `openwindow.overlap_audit`、hidden-sectorと失敗の分解は `openwindow.latent_analysis` です。

## Adaptive policy

`openwindow.trajectory_selection` は共通軌跡の各prefixだけからCNNを評価し、未来のbitsとactual Hを入力から除外します。`openwindow.large_adaptive` は、較正したriskと追加の状態特徴をbin化し、accept/discard/remeasureのpolicyをDPで求めます。最適化対象はLER制約の下での `(C0+E[rounds])/P(accept)` です。主条件はC0=0、事前指定の感度評価はC0=11 round相当です。手順と数式は `docs/adaptive_method.md`、保存済みpolicyは `results/d11_adaptive_cnn/frozen_policies.json` にあります。

配布済みのselected trajectoriesとvirtual-prior cacheから、次のcommandで4 familyの推論・policy評価・paired比較を再実行できます。既存checkpoint/policyのSHAを確認してcacheを再利用します。新規runでは全4 familyをfreezeしてからtest policyを評価します。

```bash
.venv/bin/python scripts/run_d11_adaptive.py --threads-per-inference 2 --bootstrap 500
```

結果の一覧は `results/d11_adaptive_summary.csv`、C0=11のCNN結果は `results/d11_adaptive_cnn_c11/` にあります。認証されたtarget同士の比較フラグを保存しているので、point LERだけでresource改善を判定しないでください。

全6 endpointを評価してもonline18回＋offline label6回＝24回です。Actual endpointを選んだ後、そのendpointのfailureだけを評価に用います。各Lで故障にさらされる時間自体も変わるため、測定情報だけを増減させた固定endpointの実験ではありません。

## 以前のcultivation simulatorとの連携

```bash
.venv/bin/python scripts/install_legacy_bridge.py /path/to/cultivation_repository
PYTHONPATH=/path/to/cultivation_repository/src \
  .venv/bin/python -m cultivation_swim.memory.neural sample --help
```

新しいロジックを `cultivation_swim.memory.neural` から呼び出せます。従来のZ-only recordをfull X/Z neural inputへ読み替える処理は行いません。新しいrunには新builderを使います。詳細は `docs/integration.md` を参照してください。
