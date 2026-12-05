# d=11 表面符号の開境界 post-selection と測定 round 数の適応化

実験整理日：2026-12-04。Source、checkpoint、重み付き評価データ、seed、CSV、図、再現用commandを同じpackageに収録した。

## 1. 実験で得られた結果

最終評価を rotated surface code の $d=11$、$L\in\{1,2,4,6,8,11\}$、$p=0.005$ で実施した。Visible syndrome に加え、そこから計算した virtual gap と baseline の hidden-syndrome 推定を入力し、eventual logical failure を直接学習する小型 CNN を構成した。選択モデルは19,044 parametersの JointVirtualResidualCNN である。

事前に指定した一次比較 $L=2$・validation採択率80%では、独立1,000万shotsにおける採択後LERが CNNで $7.731\times10^{-6}$、Caliper比較実装で $1.113\times10^{-5}$ となった。LER比は0.694、paired 95%区間は[0.538,0.889]である。実測採択率は80.199%対79.939%なので、CNNが単に多く棄却した結果ではない。$L=4$でも改善した一方、$L=8,11$ではCaliper比較実装が良好だった。

ここで比較したCaliperは、論文[3]に基づく独立実装で、$B=18,b=6$、online MWPM上限30回という計算予算を持つ matching-update variant である。Rootのvirtual gapはmatching model内で厳密だが、他のhidden sectorのcostと探索集合には近似がある。結果の比較対象はこの実装である。

独立300万本の共通trajectoryで adaptive policy も評価した。準備コストを含めないmemory条件では、初期 $L=1$、平均1 round、再測定なし、採択率93.65%でLER $2.848\times10^{-6}$、108 policyに対する同時95%上限 $9.470\times10^{-6}$ を得た。準備コストを11 round相当とする事前指定の感度評価では、目標LER $3\times10^{-5}$ に対し、初期 $L=1$、0.977%の再測定、平均1.022 roundsで動作し、即時accept/discardだけのpolicyより総costを0.617%削減した。両policyとも同じ目標LERの同時上限を満たす。

以下では、確率事象、学習、有限標本の評価、窓長依存性を順に記述する。

## 2. 評価する確率事象

$V_L$を実際に観測された非破壊的なdetector history、$H_L$を直後の理想的な終端読出しで初めて得られるdetector、$O_L$をraw logical observableの反転とする。固定したclosed MWPM decoderを$D_L$として、

\[
F_L=O_L\oplus D_L(V_L,H_L),\qquad
q_L(v)=P(F_L=1\mid V_L=v)
\]

を学習対象とした。Actual $H_L$と$O_L$は教師ラベル生成にだけ使用し、NNやonline score計算の入力には渡していない。終端データ測定だけをnoiselessにし、syndrome extraction中のgate、idle、reset、measurement faultsは残している。物理ノイズはStimのrotated Z-memory generatorにおける各対応パラメータを$p=0.005$としたcircuit-level modelである。

採択確率$a(v)$に対して、

\[
\epsilon(a)=\frac{E[a(V_L)q_L(V_L)]}{E[a(V_L)]}
\]

がpost-selected LERになる。従って所定の採択率でLERを最小にするsoft outputは$q_L$の順位である。Binary cross-entropyの母集団解は$q_L$であり、hidden syndrome全体の分布をnetworkに出力させる必要はない。

また、物理分布でのlog-loss excessを$\Delta\mathcal L$とすると、推定riskで作った採択集合と真の最適集合の採択率がともに$\alpha$の場合、

\[
\epsilon(A_\theta)-\epsilon(A_*)
\le\frac{E|q_L-q_\theta|}{\alpha}
\le\frac{\sqrt{\Delta\mathcal L/2}}{\alpha}
\]

を得る。これがfailure probabilityを直接学ぶ目的と、post-selectionの損失との対応である。導出は[scientific_formulation.md](docs/scientific_formulation.md)に記した。

各$L$はその時点で理想的に閉じる実験であり、$L$を変えると物理的終端と$F_L$の両方が変わる。本データは、noisy Z initializationから始まるmemory baselineである。長窓ほど情報が増えると同時に、故障にさらされる時間も長くなる。したがって以下の最小$L$はこの準備条件と停止操作についての結果である。

## 3. Cascade/Rapidsから採用した構造と学習方法

Cascade[1]の符号幾何に沿うconvolution、check-to-data写像、logical-support poolingを採用した。Rapids[2]は各roundの空間pooling後にGRUで時間情報を蓄積し、未来bufferを持つstreaming decoderである。本実験は最大長11の有限窓を扱うため、時間履歴をchannelとして保持する小型構造を用いた。原著の学習済みcheckpointのfine-tuningではなく、Cascadeから設計要素を採った独自実装である。原著と実装の対照は[sources.md](docs/sources.md)に記載した。

入力は、観測済みのX/Z detector、check種別、時刻ごとの観測mask、未観測の終端位置を区別する。最大11時刻へ右寄せした26面を$1\times1$でprojectし、幅32・6個のspatial residual bottleneck、check-to-data写像、logical/global pooling、MLPへ渡す。Class-balanced minibatchによるBatchNorm統計の変化を避けるためGroupNormを使用した。

### 3.1 Virtual gapの残差学習

Visible syndromeから通常のMWPMで求めたhidden patternを$h_0(v)$、root weightを$w_0(v)$、固定した$h_0$でのvirtual gapを$G_{\rm virt}(v)$とする。学習する物理logitは

\[
g_\theta(v)=b_L-a_LG_{\rm virt}(v)
+r_\theta(v,h_0(v),G_{\rm virt}(v),w_0(v),L,p),
\qquad q_\theta=\sigma(g_\theta).
\]

初期係数$a_L,b_L$はtraining dataで適合し、残差の最終層を0で初期化する。Baselineの$h_0$は$v$から得た推定特徴であり、実際の$H=h_0$という条件を教師ラベルへ課していない。従って残差はhidden-sectorの周辺化、sector内の縮退、物理ノイズ相関、matching modelとの差をまとめて学べる。

### 3.2 Hidden-sectorとfailureの4事象

全hidden patternをcategorical出力にする代わりに、

\[
M=1\{H_L\ne h_0(V_L)\},\qquad
u_f(v)=P(M=1\mid F_L=f,V_L=v),\quad f\in\{0,1\}
\]

の2 headを追加した。$q_\theta,u_0,u_1$から4事象$P(F_L,M\mid v)$を表すので、hidden bitの独立性を仮定せず、出力数も$2^{m_h}$へ増加しない。

\[
b(v)=(1-q)u_0+qu_1,
\qquad q_{\rm out}(v)=qu_1,
\qquad q_{\rm in}(v)=\frac{q(1-u_1)}{1-b}
\]

とすれば、$b$はhidden patternの不一致確率、$q_{\rm out}$はbaseline sector外からのfailure寄与、$q_{\rm in}$は実際のhidden patternがbaselineに一致する条件下のriskとなる。特に

\[
q-q_{\rm in}=\frac{q(u_1-b)}{1-b}
=\frac{\operatorname{Cov}(F,M\mid V=v)}{1-b}
\]

である。Hidden patternの推定精度そのものより、failureにおけるmismatchの濃縮$u_1-b$がriskの差に関係する。このheadはfull hidden beliefを再構成するものではなく、今回のdecisionに対応するcompressed posteriorである。

### 3.3 Rare-event trainingとモデル選択

各$L$の自然なfailure priorを$\pi_L$とし、失敗と成功を1:1でminibatchへ抽出した。Network出力$g$を物理logitに保つ損失は

\[
\operatorname{BCEWithLogits}(g-\operatorname{logit}\pi_L,F)
+0.1\,\operatorname{BCEWithLogits}(a_F,M)
\]

である。$a_f=\operatorname{logit}u_f$にはprior補正を加えない。Outcomeによる抽出は$P(M\mid F,v)$を変えないためである。推論時の出力は$\sigma(g)$であり、priorを二重に補正しない。Residualには係数$10^{-5}$のL2項を加えた。

Pure CNN候補ではclosed gapをsoft teacherとする初期学習を行い、その後actual failure labelで学習した。最終のteacher lossは0である。採用したjoint候補はvirtual priorから初期化し、actual failureと$M$を使った。Actual closed gapをonline特徴には含めていない。

| 候補 | parameters | 採用 checkpoint step | validation normalized AUC | 学習時間 / s |
| --- | --- | --- | --- | --- |
| TimeChannelCNN-16 | 4,578 | 2500 | 0.37873 | 508 |
| TimeChannelCNN-32 | 16,514 | 1000 | 0.37136 | 1329 |
| VirtualResidualCNN | 16,738 | 2250 | 0.07071 | 1582 |
| JointVirtualResidualCNN | 19,044 | 1500 | 0.06537 | 1242 |

候補モデルの選択基準は、validationの採択率0.70–0.95におけるrisk–coverage AUCを各$L$のfailure priorで規格化し、6条件で平均した値である。Joint候補は4,500 steps、batch512を学習し、step1,500のcheckpointを選んだ。Hybrid候補とjoint候補はcheckpoint選択基準や更新回数も異なるため、この比較だけから補助head単独の因果的効果は算出していない。

## 4. データと統計手順

Physical training poolは5,000万shotsで、49,046 failureを含む。Jointモデル用には全failureと各$L$で一様に選んだ100,000 successを保持し、計649,046 recordsの特徴を作った。Validationは各$L$で100万shots、計600万。独立window testは一次比較$L=2$だけ1,000万shots、他の5条件は各300万、計2,500万shotsとした。Teacher用には別の600,000shotsを使った。

Adaptiveには共通の物理trajectoryをtrain100万・validation100万・test300万本用意した。各trajectoryの6 endpointにおける理想的な評価ラベルを、commutingなZ-type MPPを使って生成した。各endpointに射影したcorrelated DEMと、対応する単独memory回路のDEMが最大差約$8\times10^{-17}$で一致することを確認した。Online入力には現在のprefixだけを使い、未来のbitsを渡さない。

Caliper scoringを全physical shotに実行する代わりに、評価では全failureと各$L$の20,000 successを保持し、既知の逆抽出確率で物理分布へ戻した。Final window testでscoreを計算したのは150,036 recordsである。Adaptiveではどれかのendpointで失敗したtrajectoryを全て保持し、全endpoint成功のtrajectoryを一様抽出した。Testの保持数は113,668本である。

モデル、checkpoint、較正、採択閾値はtestのscore–label対応による性能を評価する前に固定した。一次比較と$L=2$の標本数増加もtest性能を見る前に記録した。Comparisonのintervalは同じrecordを使うpaired two-phase bootstrap、500反復による。Failureの全数とsuccessの抽出誤差を別に扱う。固定LER policyの認証にはbounded-sum Chernoff上界とsuccess採択率のHoeffding下界を使い、固定Lでは54条件、adaptiveでは108条件にunion boundを適用した。Zero observed errorsはゼロLERの保証として扱っていない。

Trainingとtestのvisible patternも直接照合した。$L=2$のtestのうち、training特徴集合に存在しないpatternの物理重み割合は99.930%であり、testの1,459 failureは全て未見patternだった。これは単純なsyndrome lookupの効果を点検する診断である。Source replayでは互いに非重複の2 chunk・40,000shotsのvisible/hidden/observable、closed prediction、failure labelをseedから再現し、完全一致を確認した。

## 5. Post-selection性能のL依存性

次表の閾値はvalidationで採択率80%となるように固定したものである。Testの採択率を再調整していないため、実測採択率も併記する。

| L | 実測採択率 CNN / Caliper | CNN LER | Caliper LER | Virtual-gap LER | CNN / Caliper 比 [paired 95% CI] |
| --- | --- | --- | --- | --- | --- |
| 1 | 79.71% / 80.22% | 8.363e-07 | 8.311e-07 | 2.084e-06 | 両者2失敗 |
| 2 | 80.20% / 79.94% | 7.731e-06 | 1.113e-05 | 2.030e-05 | 0.694 [0.538, 0.889] |
| 4 | 79.68% / 79.50% | 4.141e-05 | 5.115e-05 | 8.895e-05 | 0.810 [0.653, 0.984] |
| 6 | 80.72% / 80.20% | 8.218e-05 | 8.894e-05 | 1.663e-04 | 0.924 [0.809, 1.059] |
| 8 | 80.06% / 80.00% | 1.295e-04 | 1.150e-04 | 2.250e-04 | 1.126 [1.010, 1.265] |
| 11 | 80.34% / 81.00% | 2.174e-04 | 1.732e-04 | 3.421e-04 | 1.255 [1.145, 1.372] |

$L=2$ではLERを30.6%低下させ、$L=4$では19.0%低下させた。$L=6$のratio intervalは1を含む。$L=8,11$では比較の向きが逆転する。$L=1$・80%では両者が同じ2 failureを採択しており、比のbootstrap intervalを精密な性能差の証拠として扱わない。

![窓長別のpost-selection性能](results/d11_final/window_length_risk.png)

図1：固定されたvalidation採択率50%、80%、95%に対するtest LER。Error barsはpaired抽出設計に対応する区間、三角形はzero-eventの上限を表す。各$L$は物理的な停止時刻も異なる。

![Caliperに対するLER比](results/d11_final/relative_ler_heatmap.png)

図2：選択CNN / budgeted CaliperのLER比。星印はpointwise 95% ratio intervalが1未満である条件を表す。一次比較以外の格子全体に同時有意性を与える記号ではない。Referenceで失敗が0ならratioはundefinedとした。

凍結した0.70,0.75,…,0.95の6 policyを積分したtest AUCでも、CNN/Caliper比は$L=2$で0.800 [0.705,0.910]、$L=4$で0.892 [0.791,0.998]である。6窓長平均のnormalized AUCはCNN0.07879、Caliper0.07292であり、全窓長平均ではCaliperが良い。今回の改善領域は短窓$L=2,4$である。

### 5.1 絶対確率の較正

Validationだけで各scoreのlogitに正の傾きのaffine calibrationを適合した。この操作は同じ$L$内の順位を変えない。$L=2$でCNNのraw mean predictionは$2.31\times10^{-4}$、較正後は$1.44\times10^{-4}$、testの物理failure priorは$1.459\times10^{-4}$だった。較正後test NLLはCNN0.001044、Caliper0.001028であり、80%採択領域の改善を全分布のlog likelihood改善と同一視しない。

![riskの較正](results/d11_final/risk_calibration.png)

図3：Validationでの較正後の、予測failure probabilityとtest上の頻度。Error barsはbinのHT massを分母としたPoisson-count近似であり、policy認証に使う保守的な同時上界とは別の診断である。

## 6. Hidden-sectorの寄与と窓長

Actual hidden syndromeをoffline auditにのみ用いた結果を示す。

| L | P(M=1) | P(M=1｜F=1) | P(F=1｜M=0) / P(F=1) |
| --- | --- | --- | --- |
| 1 | 0.7000 | 1.0000 | 0.0000 |
| 2 | 0.7061 | 0.9753 | 0.0840 |
| 4 | 0.7101 | 0.8961 | 0.3586 |
| 6 | 0.7081 | 0.8348 | 0.5661 |
| 8 | 0.7140 | 0.8045 | 0.6838 |
| 11 | 0.7156 | 0.7763 | 0.7865 |

全hidden patternの不一致確率は、$L=1$から11まで約70–72%でほぼ一定だった。一方、failureに占めるmismatchの割合は100%から77.6%へ減少した。従って、この条件では窓長の増加を単純な「hidden pattern全体の推定正解率の上昇」として説明できない。Failureに関係するsectorの寄与が変化している。

表の最後の列はaggregateな恒等式

\[
\frac{P(F=1\mid M=0)}{P(F=1)}
=\frac{1-P(M=1\mid F=1)}{1-P(M=1)}
\]

から得られる。$L=2$では0.084、$L=11$では0.787である。これは各$v$のratioの平均ではない。Baseline sectorに固定する操作の影響を評価する際、$P(M=1)$のみをscoreにするより、failure-weightedな$u_1$や$q_{\rm out}$を学ぶ理由を与える。

![Hidden-sector不一致のL依存性](results/d11_hidden_test_analysis/hidden_mismatch_by_round.png)

図4：Hidden mismatchの頻度と、failureにおけるその割合。長い窓でも新しい終端境界の全patternを特定する問題は残るが、logical riskへの寄与は変わる。

Auxiliary headの絶対較正には誤差が残った。$L=2$の$b$の全shot平均予測は0.77090、観測は0.70614である。Failure shotsにおける$u_1$の平均予測は0.98432、対応する$P(M=1\mid F=1)$の観測値は0.97533である。$q_{\rm out}$のmeanは予測約$1.43\times10^{-4}$、観測$1.423\times10^{-4}$だった。全$L$で$b$を4.1–8.2 percentage points過大推定しており、このheadを正確なfull belief reconstructionとして扱わない。Adaptiveでは$u_1$を候補state featureとし、実際のtrajectoryを用いたvalidation/testでそのdecisionを評価した。

## 7. Accept・discard・remeasureの選択

Scoreとして$q_L$を学習しただけでは、remeasureの価値は決まらない。追加測定によって得られる将来観測とfailure riskの分布が必要である。そこでtraining trajectoryから、riskの16 binと追加特徴の4 binからなる64状態の遷移を適合した。追加特徴は最終roundのdefect数と$u_1$を候補とし、validationで選択した。CNNでは$C_0=0,11$の両方で$u_1$が選ばれた。

各attemptの準備コストを$C_0$、停止時刻を$\tau$、採択indicatorを$A$として、目的を

\[
C_\pi=\frac{C_0+E[L_\tau]}{P(A=1)},\qquad
\epsilon_\pi=\frac{E[A F_{L_\tau}]}{P(A=1)}\le\epsilon_*
\]

とする。固定$\lambda,\rho$のもとで、

\[
J_j(s)=\min\left\{
\lambda\bar q_j(s)-\rho,\;0,\;
L_{j+1}-L_j+\sum_{s'}T_j(s'\mid s)J_{j+1}(s')
\right\}
\]

を後退計算する。各項はaccept、discard、remeasureであり、最終$L=d$ではremeasureを除く。初期分布$\mu_i$について

\[
C_0+L_i+\sum_s\mu_i(s)J_i(s)=0
\]

を満たす$\rho$を求める。これは適合した有限状態モデル内のfractional-cost最適化である。Policyはtraining/validationから選び、実際のtest trajectoryで選択された終端$F_{L_\tau}$を評価する。すべてを最終$F_d$で評価する処理にはしていない。

主条件は$C_0=0$。追加の$C_0=11$はadaptive test前に固定した感度評価であり、実際のcultivation preparation costの測定値ではない。Adaptive candidate familyには即時停止のpolicyも含めた。4 familyを全て凍結した後にtestを評価した。

| score | C0 | 目標 LER | 初期 L | 採択率 | 実測 LER | 同時95%上限 | 平均 rounds | 再測定率 | 総 cost / 採択 | 目標認証 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CNN | 0 | 3.000e-05 | 1 | 99.023% | 1.212e-05 | 2.291e-05 | 1.0000 | 0.000% | 1.0099 | yes |
| CNN | 0 | 1.000e-05 | 1 | 93.649% | 2.848e-06 | 9.470e-06 | 1.0000 | 0.000% | 1.0678 | yes |
| VIRTUAL | 0 | 3.000e-05 | 1 | 94.074% | 4.961e-06 | 1.291e-05 | 1.0000 | 0.000% | 1.0630 | yes |
| VIRTUAL | 0 | 1.000e-05 | 2 | 56.081% | 5.349e-06 | 1.690e-05 | 2.0000 | 0.000% | 3.5662 | no |
| CNN | 11 | 3.000e-05 | 1 | 99.820% | 1.469e-05 | 2.632e-05 | 1.0221 | 0.977% | 12.0437 | yes |
| CNN | 11 | 1.000e-05 | 1 | 97.873% | 5.790e-06 | 1.397e-05 | 1.1188 | 6.351% | 12.3821 | no |
| VIRTUAL | 11 | 3.000e-05 | 1 | 97.048% | 5.839e-06 | 1.409e-05 | 1.0928 | 5.926% | 12.4607 | yes |
| VIRTUAL | 11 | 1.000e-05 | 2 | 56.081% | 5.349e-06 | 1.690e-05 | 2.0000 | 0.000% | 23.1806 | no |

### 7.1 最小の通常Lと再測定の効果

$C_0=0$では、目標$10^{-5}$まで初期$L=1$が選ばれた。再測定率は0で、採択率93.65%、LER $2.848\times10^{-6}$、同時上限$9.470\times10^{-6}$である。従って、このmemory baselineでは学習したscoreによる直接post-selectionだけで目標を満たした。

$C_0=11$、目標$3\times10^{-5}$では、初期$L=1$のまま0.977%だけ追加測定した。Mean roundsは1.0221、採択率は99.820%となった。即時accept/discard policyのcost12.11842に対し、adaptive costは12.04368で、ratioは0.993833 [paired 95% CI 0.993319,0.994350]、0.617%の削減である。両者のtest同時上限はそれぞれ$2.291\times10^{-5}$と$2.632\times10^{-5}$で、同じ目標を満たしている。追加測定によりround自体は増えるが、準備済みattemptの棄却を減らして総costを下げている。

同じ$C_0=11$でも目標$10^{-5}$のselected adaptive policyは、実測LER $5.790\times10^{-6}$に対し、個別上限$1.089\times10^{-5}$、同時上限$1.397\times10^{-5}$となった。この条件でのcost低下を、保証された同一LERでの改善として数えていない。即時停止のfrozen fallbackは同時上限$9.470\times10^{-6}$を満たす。

![準備コストを含むadaptive policy](results/d11_adaptive_cnn_c11/adaptive_cost_and_risk.png)

図5：$C_0=11$のCNN policy。左から総cost、test accepted LERと同時上限、選択された初期$L$を示す。図中のpoint estimatesだけで目標達成を判定せず、表の同時上限を用いる。

![初期窓長依存性](results/d11_adaptive_cnn_c11/adaptive_initial_rounds.png)

図6：初期$L$を固定してpolicyを選んだ場合の窓長依存性。Remeasureは次のscheduled endpointへ進み、上限は$d=11$である。

Adaptive比較で使ったvirtual-score policyは、同じ64状態DPとvalidationルールを使う対照である。これはvirtual gapそのものの全ての可能なpolicyに対する最適値ではない。固定Lの連続閾値実験とpolicy familyが異なるため、それぞれの結果を区別した。

## 8. 「必要Lの閾値」と有限標本の認証

固定Lの連続閾値について、目標$10^{-5}$用にvalidationで選んだpolicyの結果を示す。

| L | 方法 | 採択率 | 失敗数 | LER | 個別95%上限 | 54条件同時95%上限 | 目標1e-5認証 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | CNN | 92.93% | 10 | 3.587e-06 | 7.964e-06 | 1.041e-05 | no |
| 1 | Caliper | 97.37% | 12 | 4.108e-06 | 8.583e-06 | 1.104e-05 | no |
| 1 | Virtual gap | 90.89% | 8 | 2.934e-06 | 7.056e-06 | 9.423e-06 | yes |
| 2 | CNN | 41.92% | 4 | 9.541e-07 | 3.110e-06 | 4.476e-06 | yes |

このfamilyに限った最小認証LはCNNで2、virtual gapで1である。CNNの$L=1$ policyは実測LER $3.587\times10^{-6}$で個別95%上限も$10^{-5}$未満だが、54条件の同時上限が僅かに上回った。一方、独立adaptive experimentのCNN policyでは$L=1$で108条件同時上限を満たした。これは異なるvalidation sampleとpolicy familyで評価した結果であり、物理的に矛盾していない。

従って本データから得られる回答は、定義したZ-memory準備条件において、通常の初期窓を$L=1$まで短縮し、所定のpost-selected LERを満たすfrozen policyが得られた、ということである。$L=d/2$のような普遍的な必要round数をこの実験から当てはめてはいない。さらに$L=2$だけtestが1,000万shotsで、他は300万なので、認証能力にも差がある。

初期状態のfidelityとsyndrome分布をcultivation後のものへ置き換えれば、同じ$q_L$・joint head・trajectory DPを用いて、その準備条件に対する最小Lを測定できる。本packageの今回の実測範囲は上記の$d=11$ memory条件である。

## 9. 計算量、再現性、実装への組込み

Samplingとlabelingは20,000-shot chunk、Caliper scoringは100-record chunkへ分け、空いたProcessPoolExecutor workerに順次配分した。Chunk seedは事前に固定し、worker完了順に依存しない。Model trainingはCPU・2 threadsで実行した。4候補のtraining wall timeは表に示し、GPUは使用していない。

| 処理 | Online MWPM | Offline label | 1 sampleの計 |
| --- | --- | --- | --- |
| Pure CNN、単独window | 0 | 1 | 1 |
| Joint CNN、単独window | 3 | 1 | 4 |
| Caliper B18/M30、単独window | 最大30 | 1 | 最大31 |
| Joint CNN、全6 endpointのtrajectory | 最大18 | 6 | 最大24 |

比較時のCNN特徴はCaliperのroot計算を再利用し、追加MWPMを実行しない。Hidden auxiliary labelsとpolicy評価も追加復号0回である。Source replay監査の2 chunkは既存labelに1回追加し、最大32回だった。初期M32監査ではlabel込み33回となっていたため、最終比較はM30へ変更し、M30/M32のvalidation感度を保存した。Historical metadataを実際より少ない計算回数へ書き換えてはいない。

全hidden patternの列挙、一般ILPによる全sectorの最適化、M30を全6 endpointで独立実行するadaptive Caliper比較は行っていない。最後の方法はlabel込み最大186回となり、指定された計算予算に合わない。採用モデルのonline計算は3回のMWPMと1回の小型CNNである。

再現用の主要commandは[README.md](README.md)にまとめた。Physical dataの再生成は`python scripts/reproduce_data.py --workers 6 --include-teacher --include-trajectories`、adaptive一式は`scripts/run_d11_adaptive.py`、図の再生成は`scripts/replot.py`を使う。前のcultivation simulatorには、`scripts/install_legacy_bridge.py`により`cultivation_swim.memory.neural`を追加できる。新しいbuilderで生成したfull X/Z recordsを使い、従来のZ-only dataを異なる観測条件へ暗黙に読み替えない。

保存物にはsource、tests、4モデルのcheckpoint、選択済みの重み付きrecords、score/prediction cache、M-label sidecar、frozen policies、CSV、PNG/PDF、seedと依存versionを含めた。再生成可能な全physical shardsとtraining memmapは配布archiveから除き、完全なmanifestと生成scriptを含めた。独立レビューは[final_review.md](docs/final_review.md)、各ファイルのhashは`provenance/release_manifest.json`にある。

## 参考文献

1. A. Gu et al., *Scalable Neural Decoders for Practical Fault-Tolerant Quantum Computation*, arXiv:2604.08358v1. https://arxiv.org/html/2604.08358v1
2. Jin et al., *Scaling classical hardware for accurate real-time quantum error correction*, arXiv:2611.26447v1. https://arxiv.org/html/2611.26447v1
3. R. Mehta et al., *The practical cost of magic state cultivation*, arXiv:2610.06828v1. https://arxiv.org/html/2610.06828v1

Caliper論文[3]自身もvisible syndromeのみからeventual failureを学習する方向とaccept/reject/continueを挙げている。本実験で具体化したのは、virtual-gap残差、failureに条件付けたhidden-sector summary、rare-event prior補正、および$d=11$の独立評価とresource-cost DPの組合せである。
