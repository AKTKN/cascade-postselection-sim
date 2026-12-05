# 開境界 post-selection のニューラルモデルと学習対象

## 1. 推定する確率と開境界への学習

観測済み detector を $V$、理想的な終端読出しから得られる未観測 detector を $H$、raw logical observable を $O$ とする。本実験では終端までの固定された closed MWPM decoder を $D$ として、教師ラベルと推定対象を

\[
F=O\oplus D(V,H),\qquad q_L(v)=P(F=1\mid V=v)
\]

と定める。NN は現在の窓において、この固定された後続の訂正が失敗する確率を推定する。$H$ は教師ラベルの生成にのみ利用し、推論入力には含めない。各 $L$ の実験はその時点で理想的に閉じるため、$F_L$ は $L$ とともに変わる。異なる $L$ の結果は、同一の終端事象について観測情報だけを追加する比較ではない。

Closed 入力で学習されたネットワークは通常 $P(F\mid V,H)$ を近似する。既存 checkpoint の終端 token を欠測 token に置換するだけでは、

\[
P(F=1\mid V=v)=\sum_h P(F=1,H=h\mid V=v)
\]

を計算する根拠が与えられない。そこで本実装は、実際に終端 detector を除いた入力と、全 hidden sector を含む物理サンプル由来の $F$ で学習する。Proper binary cross-entropy の母集団最小化解は $q_L(v)$ である。この直接学習には hidden posterior 全体の明示的な出力は必要ない。

Cascade の幾何構造を利用する convolution、check-to-data 写像、logical pooling は有用な設計要素である。Rapids の GRU は継続的な長い stream の時間統合に対応する。本実験は最大 $L=d=11$ の有限窓を対象とするため、時間長を固定した temporal-channel projection を採用した。以下は独自の小型実装であり、Cascade/Rapids の公式 checkpoint を微調整したものではない。原論文の構造については [sources.md](sources.md) を参照されたい。

## 2. TimeChannelCNN

入力は $(L+1)\times(d+1)\times(d+1)$ の token grid である。最初の $L$ 層は実際の観測、末尾は構造上存在するが未観測の終端 detector の位置を表す。Token 0/1 は観測済み Z detector、2/3 は X detector、4 は構造上の不在、5/6 は未観測 Z/X detector を表す。実際の終端 syndrome を末尾に入力するとモデルは例外を送出する。

観測履歴を最大 $d$ 個の時刻 channel に右寄せし、各時刻について符号付き detector 値 $-1,+1$ と観測 mask を保持する。さらに check 種別2面、終端の未観測種別2面を付加する。したがって $d=11$ では入力は $2d+4=26$ channel である。時刻方向の平均は取らず、異なる時刻の bit は個別 channel として最初の学習可能な $1\times1$ convolution に入る。

Temporal projection の後は、幅 $C=16$ または $32$ の spatial residual bottleneck を6個使用する。各 block は GroupNorm、SiLU、channel を $C/4$ に縮小する $1\times1$ convolution、$3\times3$ convolution、幅を戻す $1\times1$ convolution を持つ。空間受容野は13であり $d=11$ のパッチを覆う。GroupNorm を用いるため、failure/success を均衡化した minibatch の比率が BatchNorm の running statistics に記録される問題を避けられる。

最後に $2\times2$ check-to-data 写像を行い、logical operator の support 上の pooling と全空間 pooling を連結する。既知の $\operatorname{logit}p,L/d$ と合わせて MLP が physical failure logit $g_\theta(v)$ を出力する。推定値は $\sigma(g_\theta(v))$ である。現在の d11 実験では local hidden auxiliary head の loss weight は0であり、その出力を学習済みの hidden posterior として用いていない。

実装は `src/openwindow/model_large.py` と `large_train.py` にある。この構造は最大窓長を固定しており、学習済みのまま任意長の stream に外挿する構造ではない。

## 3. VirtualResidualCNN

大きい符号では、局所 CNN だけで global matching の情報を限られた学習量から回収することが負担になる。そこで visible syndrome のみから通常の MWPM を行い、その推定 hidden syndrome を $h_0(v)$、root の重みを $w_0(v)$、固定した $h_0$ の virtual gap を $G_{\rm virt}(v)$ とする。

入力には既存の visible token に加え、

\[
\operatorname{logit}p,\quad L/d,\quad G_{\rm virt}/10,
\quad w_0/50,\quad |h_0|/m_h
\]

と $h_0$ の各 bit を含める。推定 boundary の check 位置に $2h_{0,j}-1$、その他に0を置いた空間 plane を $1\times1$ projection し、最初の CNN 特徴に加算する。実際の $H$ はここには入らない。

Training dataset 上で物理 sampling weight を用い、virtual gap から初期 logit を

\[
g_{0,L}(v)=b_L-a_LG_{\rm virt}(v),\qquad a_L\ge0
\]

として logistic likelihood で適合する。最終モデルは

\[
g_\theta(v)=g_{0,L}(v)+r_\theta(v,h_0(v),G_{\rm virt}(v),w_0(v))
\]

を用いる。Residual の最終線形層を0で初期化するため、学習開始時点の出力は適合済み virtual-gap prior に一致する。その後は実際の $F$ で residual を学習する。

$h_0$ は $v$ から決まる入力特徴であり、実際の hidden state を $H=h_0$ と固定した conditional target ではない。正確には

\[
P(F=1\mid V=v,h_0(V)=h_0(v))=P(F=1\mid V=v)
\]

である。母集団で十分な表現力を持つ場合、理想的な residual は

\[
r_*(v)=\operatorname{logit}q_L(v)-g_{0,L}(v)
\]

となる。これは hidden-sector の不確実性、最小重み近似で失われる縮退、物理ノイズの相関、decoder model と物理 sampling model の相違を合わせて補正する。Residual 全体を測定エラーだけの寄与と解釈する定義ではない。

実装は `hybrid_model.py` と `hybrid_train.py` にある。Standalone のオンライン計算は virtual prior の3回の MWPM と1回の CNN inference である。比較実験では budgeted Caliper の cached root features を再利用し、追加 decoding を行わない。

## 4. Rare-event learning の物理 prior 補正

各 $L$ の物理 failure prior を $\pi_L=P(F=1)$ とし、training population からの頻度で推定する。Failure を十分学習するため minibatch の F=0/1 比率を1:1にする。この outcome-stratified 分布を $\widetilde P$ とすれば

\[
\operatorname{logit}\widetilde P(F=1\mid v)
=\operatorname{logit}P(F=1\mid v)-\operatorname{logit}\pi_L.
\]

したがって最終 training loss は

\[
\operatorname{BCEWithLogits}
\bigl(g_\theta(v)-\operatorname{logit}\pi_L,F\bigr)
\]

とする。これによりモデルの出力 $g_\theta$ 自体は物理分布の logit となり、推論時に再度 prior 補正を加える必要はない。各 $L$ を均等に巡回するため、長窓の failure が短窓の学習を数だけで支配しない。

Pure TimeChannelCNN は、独立した pilot training records の closed gap を soft teacher とする1000 steps の初期学習を行い、その後3000 steps の true-F training に移る。Closed teacher の probability は training data 上で較正する。最終段階の teacher loss は0である。VirtualResidualCNN はこの teacher を使用せず、training data で適合した virtual prior と true-F loss を用いる。実際の step 数、seed、選択された checkpoint、regularization は各 run の `training.json` に保存される。

Weak residual L2 regularization を加える実験では、unregularized BCE の厳密な母集団最適解から正則化による偏りが入り得る。モデルの学習 objective と、held-out post-selection 性能は別々に記録する。

## 5. Hidden-sector mismatch を4事象に圧縮する追加モデル

以下は実装済みの検証仮説であり、性能改善は独立 test によって判定する。全 $2^{m_h}$ hidden pattern を出力する代わりに

\[
M=1\{H\ne h_0(V)\}
\]

を定義し、failure と mismatch の4事象を学ぶ。既存の $q_\theta(v)=P_\theta(F=1\mid v)$ に加えて2個の logit $a_0,a_1$ を出力し、

\[
u_f(v)=\sigma(a_f(v))\approx P(M=1\mid F=f,V=v)
\]

とする。この因数分解は hidden bit の独立性を仮定しない。4事象の確率は

\[
P_\theta(F=f,M=m\mid v)
=q_\theta(v)^f(1-q_\theta(v))^{1-f}
u_f(v)^m(1-u_f(v))^{1-m}
\]

であり、常に非負かつ和が1である。特に

\[
q_{\rm outside}(v)=q_\theta(v)u_1(v),\qquad
b_{\rm miss}(v)=(1-q_\theta(v))u_0(v)+q_\theta(v)u_1(v)
\]

は、それぞれ推定 hidden sector の外からの failure の寄与と、hidden sector が一致しない確率を表す。$u_1(v)$ は全 failure probability のうち outside sector が占める割合である。

さらに $b=b_{\rm miss}(v)<1$ であれば、推定 sector に実際の hidden syndrome が一致する条件下の risk は

\[
q_{\rm in}(v)=P_\theta(F=1\mid M=0,v)
=\frac{q_\theta(v)(1-u_1(v))}{1-b},
\qquad
q_\theta(v)-q_{\rm in}(v)
=\frac{q_\theta(v)(u_1(v)-b)}{1-b}.
\]

この式により、hidden mismatch の頻度 $b$ と、failure における mismatch の濃縮 $u_1-b$ を区別できる。Fixed-sector の virtual-gap 近似と open risk の差を議論する際は、この joint distribution に基づく分解を用いる。

同じ関係は条件付き共分散を用いて

\[
q(v)-q_{\rm in}(v)
=\frac{\operatorname{Cov}(F,M\mid V=v)}{1-b(v)}
\]

と書ける。したがって、推定 hidden pattern の正解確率が高いことは近似を良くする一つの条件であるが、$F$ と $M$ の条件付き相関が小さいことも fixed-sector risk を open risk に近づける。各窓長の全体平均で測定した相関の低下は、各 $v$ における条件付き独立性の証明とは区別して扱う。

Virtual gap から作る probability proxy を $q_{\rm virt}$ とすれば、

\[
q-q_{\rm virt}=(q-q_{\rm in})+(q_{\rm in}-q_{\rm virt})
\]

と分解できる。第1項は hidden sector を固定する影響、第2項は固定 sector 内の重み・縮退・物理ノイズモデルの近似に対応する。$G_{\rm open}=\log[(1-q)/q]$、$G_{\rm in}=\log[(1-q_{\rm in})/q_{\rm in}]$ と定義すると、$q,q_{\rm in}\ll1$ では

\[
G_{\rm in}-G_{\rm open}
=\log\frac{1-b}{1-u_1}
+\log\frac{1-q_{\rm in}}{1-q}
\simeq\log\frac{1-b}{1-u_1}.
\]

これは hidden-sector の影響だけに対応する log-odds の補正である。理論式は真の確率についての恒等式であり、学習済み head を代入する場合の精度は独立データの joint calibration で評価する。

Selection は $F$ のみに依存するので、case-control sampling の下でも $P(M\mid F,v)$ は変わらない。Balanced minibatch では

\[
\mathcal L=
\operatorname{BCEWithLogits}(g_\theta-\operatorname{logit}\pi_L,F)
+\beta\operatorname{BCEWithLogits}(a_F,M)
\]

を用いる。Auxiliary term に prior offset は不要である。$H$ は source shard の行照合を伴う offline sidecar `hidden_mismatch_labels.npz` から教師ラベル $M$ を作るためにだけ読み、forward には渡さない。既存の actual-H records を使うため追加 decoding は0回である。

実装は `joint_hybrid_model.py` と `joint_hybrid_train.py` にある。Architecture identifier は `joint_virtual_residual`、head の出力 `hidden_mismatch_logits[:,f]` は $a_f$ である。Checkpoint は validation 上の acceptance 0.70–0.95 における risk–coverage AUC を物理 failure prior で規格化し、各 $L$ に均等な重みを与えて選ぶ。較正は checkpoint 選択後に行う。NLL と acceptance 0.8/0.9 の LER も併記する。

## 6. Accept・discard・remeasure との対応

現在窓での $q_L(v)$ は accept の failure risk を与える。Remeasure の評価には、追加 round による状態変化と将来観測の分布が必要である。本実験の adaptive analysis は、物理的に共通の trajectory 上で複数 $L$ の入力と label を保存し、training trajectories から有限状態の継続価値を推定する。

追加 head の $u_1(v)$ は、同じ $q_L$ でも failure が baseline 外の hidden sector にどの程度由来するかを区別する候補 state である。これは remeasurement の効果を直接定義する量ではなく、将来 trajectory の conditional distribution を予測するための特徴として検証する。Policy の state を粗視化した dynamic programming は、その state に基づくモデル内の最適化であり、full syndrome history に関する厳密な POMDP 最適解ではない。実際の accepted LER と測定コストは、凍結した policy を独立 trajectory に適用して評価する。
