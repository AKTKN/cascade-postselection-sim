# 同一ショットでの virtual gap と closed gap の検証

元の rotated surface-code Z-memory の評価ショットを使い、gap のグラフ構築と論理クラス制約を独立に実装して照合した。対象は「可視 syndrome から、同じショットでの closed MWPM の失敗を予測する」という元の評価である。物理ノイズ率は 0.005、バッファは0、最後の破壊的 Z 測定は noiseless。最終 extraction のゲートノイズは元のまま残る。hidden syndrome をゼロにする対照回路はこの集計に含めていない。

![元のショットで比較した2つのgap](paired_gaps.png)

## 同じ物理回路で比較した3つのスコア

- **Virtual（元の定義）**。open MWPM の解が与えた終端 detector のパリティを固定し、同じパリティを満たす2つの論理クラスの最小コストを比較する。
- **境界辺を固定**。open MWPM の解が実際に選んだ時間境界の各辺をそのまま固定する。選んだ辺の寄与を可視 syndrome から XOR で除き、それ以外の時間境界辺も使えないようにして、空間方向で両論理クラスを解く。選んだ辺のコストは共通で、差で相殺される。これは付録C・図23の境界処理を単一の window に適用した比較である。
- **Closed**。理想的な終端読み出しで得た実際のパリティを固定する。表は両クラスのコスト差の絶対値。元の報告で使った closed decoder の予測に対する符号付きスコアも再集計し、数値ファイルに併記した。

すべての手法で採択後の失敗を同一の closed-decoder 予測と物理 observable の不一致で数えた。元の audit と confirm は合わせて4,482万ショット。保存された全失敗および一様抽出した成功からなる268,262行すべてを再計算し、抽出確率で重み付けした。各条件で native MWPM グラフの辺から再計算した closed のクラスコストは保存値と一致した。元の hidden パリティを固定した場合の virtual gap の最大絶対差は全条件で 0.000002 未満である。open decode で再推定した hidden パリティもすべての保存行で一致した。MWPM ソルバーは両実装とも PyMatching。小グラフでは全辺部分集合を総当たりして両方の境界制約を検証した。

| d = L | 物理ショット数 | gap が closed と1%以上違う割合（元の virtual） | Virtual の採択後 LER | 境界辺固定の採択後 LER | Closed の採択後 LER |
|---:|---:|---:|---:|---:|---:|
| 11 | 1,780,000 | 14.4% | 3.396 × 10⁻⁴ | 3.603 × 10⁻⁴ | 9.129 × 10⁻⁶ |
| 13 | 2,380,000 | 13.9% | 2.048 × 10⁻⁴ | 2.164 × 10⁻⁴ | 2.101 × 10⁻⁶ |
| 15 | 3,380,000 | 13.0% | 1.032 × 10⁻⁴ | 1.095 × 10⁻⁴ | 7.396 × 10⁻⁷ |

採択後 LER は abort rate 20% で同点を割合採択した値。d = L = 15 では virtual が採択した失敗279件すべてで推定 hidden syndrome が実際と異なり、うち277件を closed スコアでは棄却した。従って全体として近い gap 値と、大きく異なる採択後 LER が同時に観測される。これは元の回路とラベルについての再計算である。新しい終端ノイズ規約の妥当性をこの比較から判定することはできない。

## 論文条件に寄せた対照実験

Mishima らの改訂版では、局所的な conventional complementary gap の計算に図23の境界辺固定を使い、全 window の最小値を global gap と比較している。図24(b)・25は d = 7、p = 0.001、合計70ラウンド、commit = buffer = 7。図25の縦軸は gap 値を条件とした LER である。[Mishima et al., Appendix C](https://arxiv.org/html/2605.14637v2#A3)

こちらの対照実験では Stim の rotated Z memory で Clifford 後・round 開始時データ・reset 後・測定前に一様パラメータ p を指定し、最後の破壊的読み出しを理想化した。各 p で新規16,384ショットを生成した。各ショットについて、同じ回路・同じ全 detector 列を global、buffer 7、buffer 0 で復号した。buffer 0 のこの対照は**連続する複数の window**であり、上の単一 window の母集団とは異なる。commit の辺上の推定誤りを次の window の syndrome に反映し、全 window から組み立てた補正が元の全 detector を満たすことを全ショットで検査した。最後は残った window 全体を閉じて復号した。著者の実行回路と乱数を照合した完全再現ではない。

| p | buffer | gap 差1%以上の件数 | 割合 | global の失敗 | sliding の失敗 |
|---:|---:|---:|---:|---:|---:|
| 0.001 | 7 | 383 | 2.34% | 4 | 4 |
| 0.001 | 0 | 3,830 | 23.38% | 4 | 25 |
| 0.005 | 7 | 858 | 5.24% | 1,756 | 1,760 |
| 0.005 | 0 | 8,298 | 50.65% | 1,756 | 3,147 |

p = 0.001、buffer 7 の383件はすべて sliding 側が過小評価した。p = 0.005、abort 20% で各 decoder 自身の失敗を評価すると global 4.65%、buffer 7 が4.72%、buffer 0 が13.54%。p = 0.001 の標本で abort 20% 後に観測した失敗はすべて0件であり、その点での LER の同等性は判定できない。1% 判定にはゼロ付近の数値誤差を除くため 0.00003 の絶対許容幅を併用した。

9条件の全数値、採択失敗の内訳、個別ショット、乱数 seed は [results.json](results.json) に収録。[PDF版の図](paired_gaps.pdf)

## 再計算

元の prepared point と audit・confirm データを含む simulator checkout で実行する。計算はローカルのみ。入力ショットは48行ずつ、sliding の新規評価は64行ずつ処理する。

```bash
source research/surface_window/env.sh
for i in {0..8}; do python research/surface_window/check_virtual_gap.py "$i"; done
python research/surface_window/check_sliding_gap.py .001
python research/surface_window/check_sliding_gap.py .005
python research/surface_window/summarize_gap_audit.py
python -m pytest -q tests/test_window_cut.py
```
