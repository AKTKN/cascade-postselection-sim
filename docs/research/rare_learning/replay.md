# 推論と実験の再現

ローカル WSL の simulator リポジトリ直下で実行する。前提は既存の cascade_postselection Conda 環境、隣接する cascade-decoder、qec-benchmark-catalog、元の handoff の d11 学習済み CNN。パッケージと元の回路ハッシュは計数と一緒に保存した。[実験メタデータ](experiment.json)

新しく生成した推論用の重みと9つの prepared point はアーカイブにまとめた。元の handoff の `resources/legacy/open_window_learning_d11/open_window_learning/results/d11_joint32/model.pt` は提供済みのものを使う。作業機にはこれも含む完全版が `runs/surface-hidden-mixture/surface_window_estimators.zip` にある。[推論用アセット](inference_assets.zip) · [チェックサム](bundle.json) · [隔離ディレクトリでの照合](isolated_replay.json)

```bash
source research/surface_window/env.sh
unzip -n docs/research/rare_learning/inference_assets.zip
python research/surface_window/mixture_release.py predict-window --d 11 --L 4 --input visible.npy --output window_risk.npy
python research/surface_window/mixture_release.py predict --d 11 --L 4 --input visible.npy --output original_closed_failure_risk.npy
```

入力は該当回路の prepared detector 順序に並んだ可視ビットを little-endian で pack した二次元 uint8 配列。最終バイトの padding はゼロ。各出力はリスク順序を表し、小さいスコアから採択する。異なる回路に適用する場合は当該回路の物理条件が必要になる。

最初の9点のケース・コントロールデータと旧モデルは[以前の再現手順](../../../research/surface_window/README.md)で準備する。補正後の保存済み200,000ショットは[補正後の手順](../surface_buffer0/README.md)に従う。今回の新規ショットは全て seed とチャンクサイズを固定した。下記はモデル・曲線のための直列実行例である。レアイベント学習の各実験および順位学習に必要な中間ファイルの作成コマンドは[重要サンプリング](training/README.md)、[負例抽出](controls/README.md)、[順位学習](objective/README.md)、[条件付き陽性例](positive/README.md)、[物理確率教師](window_bound/learning.md)に記録した。再学習した CatBoost はバイナリ中の作成日時等によりハッシュが変わり得るので、配布済み凍結ファイルとは独立の作業コピーで学習する。

```bash
source research/surface_window/env.sh
for i in {0..8}; do
    python research/surface_window/hidden_mixture.py "$i" train augment select cal
    python research/surface_window/coupled_sectors.py "$i" train augment select cal
    python research/surface_window/mixture_fresh.py "$i"
    python research/surface_window/mixture_inference.py "$i"
    python research/surface_window/window_risk_learning.py "$i"
    python research/surface_window/window_strip_estimator.py "$i"
done
for i in 0 1 2; do python research/surface_window/mixture_inference.py "$i" --archive; done
python research/surface_window/window_risk_learning.py
python research/surface_window/window_strip_estimator.py
python research/surface_window/window_strip_comparison.py
python research/surface_window/learn_mixture.py
python research/surface_window/learn_mixture.py --coupled
python research/surface_window/sample_scaling.py
python research/surface_window/rare_controls_ensemble.py
python research/surface_window/rare_objective.py
python research/surface_window/mixture_selection.py
python research/surface_window/mixture_evaluation.py fresh
python research/surface_window/mixture_evaluation.py archive
for section in scaling original corrected; do python research/surface_window/mixture_report.py "$section"; done
```

元の回路に対する主要な限界検証を再実行する場合は以下を使う。最終の比較には固定された4 seed 全てが必要である。外側の状態は物理分布から初期化し、内側の状態の相関はその外側標本の中にとどめた。

```bash
source research/surface_window/env.sh
for seed in 9200000 9310000 9420000 9530000; do
    python research/surface_window/mixed_bound.py --n 256 --k 256 --repeats 256 --seed "$seed"
done
python research/surface_window/targeted_bound.py closed
python research/surface_window/targeted_bound.py compare
python research/surface_window/validate_bound.py
```

補正後の回路では `window_ambiguity.py` が物理分岐を列挙する。`window_oracle_check.py --d D --L L --shots N` が独立回路で閾値を検証する。実際の D、L、N、seed、計数は[同時限界表](corrected/simultaneous_limits.csv)に含めた。大きな計算はローカル WSL の CPU で行い、ブートストラップではショット配列を再生成せず、同じ標本上の重みを変更した。
