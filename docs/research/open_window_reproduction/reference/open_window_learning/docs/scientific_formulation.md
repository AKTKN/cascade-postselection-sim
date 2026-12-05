# 有限窓の conditional logical risk と adaptive post-selection

## 1. 物理事象の定義

距離 $d$ の符号で $L$ rounds を測定し、時刻 $L$ までの非破壊的な detector record を $V_L$ とする。その直後に理想的な終端測定を行うという評価手順を固定し、そこで初めて得られる detector を $H_L$、logical observable の反転を $O_L$ とする。終端で用いる recovery decoder $D_L$ を固定したとき、失敗ラベルは

\[
F_L=O_L\oplus D_L(V_L,H_L)
\]

である。本実験で学習する soft output は

\[
q_L(v)=P(F_L=1\mid V_L=v)
=\sum_hP(H_L=h\mid v)P(F_L=1\mid v,H_L=h).
\]

Actual $H_L$ はラベル生成にだけ使用する。各 $L$ で終端操作を仮定するため、$F_L$ 自体が $L$ とともに変化する。長い窓では情報と物理故障の機会の両方が増える。

採択確率を $a(v)\in[0,1]$ とすると、採択後の LER は

\[
\epsilon(a)=\frac{E[a(V_L)q_L(V_L)]}{E[a(V_L)]}.
\]

従って所定の採択率 $\alpha$ で LER を最小化する policy は、$q_L$ の小さい順に採択する閾値則である。これは hidden syndrome を個別に最尤推定する問題と異なる損失関数を持つ。Baseline が返す $h_0(v)$、virtual gap、correction weight は $v$ の決定論的な関数なので、これらを特徴として追加しても学習対象は同じ $q_L(v)$ である。

## 2. Direct risk learning の正当化

物理分布に関する binary log loss を $\mathcal L(g)$ とすると、

\[
\mathcal L(g)-\mathcal L(q_L)
=E\,D_{\rm KL}\!\left(\operatorname{Bern}(q_L(V_L))\Vert
\operatorname{Bern}(g(V_L))\right).
\]

従って表現力とデータが十分な場合の母集団最小化解は $g=q_L$ であり、全 hidden pattern を出力する必要はない。採択率 $\alpha$ が等しい真の最適集合 $A_*$ と推定 risk に基づく集合 $A_g$ を比較すると、

\[
0\le\epsilon(A_g)-\epsilon(A_*)
\le\frac{E|q_L-g|}{\alpha}
\le\frac{1}{\alpha}\sqrt{\frac{\mathcal L(g)-\mathcal L(q_L)}{2}}.
\]

第一の上界は $\int_{A_g}g\le\int_{A_*}g$ と、集合の対称差上の誤差から得られる。第二の上界には Bernoulli 分布の Pinsker 不等式と Jensen 不等式を使う。ここでの log-loss excess は物理分布に関する量であり、有限モデルの最適化誤差が自動的に小さくなるという仮定は置いていない。

Rare-event learning では失敗と成功を均等に抽出する。物理 prior を $\pi_L=P(F_L=1)$ とし、network の出力 $g_\theta$ を物理 logit として定義すれば、balanced minibatch に対する損失は

\[
\operatorname{BCEWithLogits}\bigl(g_\theta-\operatorname{logit}\pi_L,F_L\bigr)
\]

となる。これは各 $v$ において真の物理 posterior と一致する母集団解を持つ。推論では $\sigma(g_\theta)$ をそのまま使用する。有限標本での較正は独立 validation で行う。

Closed gap を教師にする場合、理想的な teacher が $P(F_L=1\mid V_L,H_L)$ であれば、その soft label を $V_L$ のみから学習する条件付き期待値は $q_L$ になる。Minimum-weight gap の logistic transform はこの posterior の近似である。そのため、本実験では closed-gap teacher は pure CNN の初期学習に限り、最終段階は物理 failure label を使う。

## 3. Hidden-sector の不確実性を task に対応させる

Baseline の推定を $h_0(v)$ とし、

\[
M=1\{H_L\ne h_0(V_L)\},\qquad
u_f(v)=P(M=1\mid F_L=f,V_L=v)
\]

を定める。$q_L,u_0,u_1$ は $P(F_L,M\mid v)$ の4事象を表す。全 $2^{m_h}$ hidden pattern を推定する head と異なり、出力次元は hidden bit 数に依存しない。また hidden bit の独立性を仮定しない。

\[
b(v)=P(M=1\mid v)=(1-q_L)u_0+q_Lu_1,
\qquad q_{\rm out}(v)=P(F_L=1,M=1\mid v)=q_Lu_1.
\]

$b<1$ なら baseline sector に実際の hidden syndrome が一致する条件下の risk は

\[
q_{\rm in}(v)=\frac{q_L(v)(1-u_1(v))}{1-b(v)},
\qquad
q_L-q_{\rm in}=\frac{q_L(u_1-b)}{1-b}
=\frac{\operatorname{Cov}(F_L,M\mid V_L=v)}{1-b}.
\]

この恒等式から、hidden pattern の推定精度 $1-b$ だけでは virtual gap の妥当性を判断できないことが分かる。影響を決めるのは failure における mismatch の濃縮 $u_1-b$ である。Virtual-gap probability を $q_{\rm virt}$ とすれば、

\[
q_L-q_{\rm virt}=(q_L-q_{\rm in})+(q_{\rm in}-q_{\rm virt}).
\]

この二つの項は、hidden-sector を固定する誤差と、固定した sector 内での最小重み・縮退・ノイズモデルの近似を分ける。上式は真の確率について厳密である。学習した head で評価する場合は joint calibration による検証が必要になる。

本実装は $a_f=\operatorname{logit}u_f$ を出力し、

\[
\mathcal L_{\rm train}
=\operatorname{BCEWithLogits}(g_\theta-\operatorname{logit}\pi_L,F_L)
+\beta\operatorname{BCEWithLogits}(a_{F_L},M)
\]

を用いる。Failure stratum 内では $P(M\mid F_L,v)$ が case-control 抽出で変化しないため、第2項には prior offset を加えない。

## 4. 再測定の目的関数

Window 長の候補を $L_0<L_1<\cdots<L_K=d$ とし、stopping time を $\tau$、採択 indicator を $A$ とする。準備コストを round 相当量 $C_0$ とした目的は

\[
\min_\pi \frac{C_0+E_\pi[L_\tau]}{P_\pi(A=1)},
\qquad
\frac{E_\pi[A F_{L_\tau}]}{P_\pi(A=1)}\le\epsilon_*.
\]

主評価は memory benchmark の $C_0=0$、感度評価は事前に固定した $C_0=d$ である。後者は既存 resource preparation の測定値ではなく、discard に upstream cost がある場合の明示的なシナリオである。

較正済み risk と追加特徴から有限状態 $s$ を構成し、training trajectory から $\bar q_j(s)$ と遷移 $T_j(s'\mid s)$ を適合する。Penalty $\lambda$ と fractional objective の候補値 $\rho$ を固定すると、

\[
J_j(s)=\min\left\{
\lambda\bar q_j(s)-\rho,\quad 0,\quad
L_{j+1}-L_j+\sum_{s'}T_j(s'\mid s)J_{j+1}(s')
\right\}.
\]

三項は accept、discard、remeasure に対応する。終端 $j=K$ では第三項を除く。初期分布を $\mu_i$ として

\[
C_0+L_i+\sum_s\mu_i(s)J_i(s)=0
\]

を満たす $\rho$ を求めれば、適合した有限状態モデルでの
$(C_0+E[L_\tau]+\lambda E[Aq_{L_\tau}])/P(A)$ を最小化できる。

この計算が必要なのは、現在の $q_L$ だけでは将来の観測がどれだけ decision を改善するかが決まらないためである。$u_1$ は追加の状態特徴として使えるが、remeasure を決める量そのものは上記の継続価値である。Frozen policy の評価では実際の共通 trajectory と選択した endpoint の $F_{L_\tau}$ を使うため、状態の粗視化に伴う予測誤差も実測 LER に反映される。
