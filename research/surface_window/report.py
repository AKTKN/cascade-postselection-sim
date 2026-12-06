"""Write the numerical report, provenance, and plots from completed experiment outputs."""
import csv
import hashlib
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from data import OUT,POINTS,ARCHIVE,SPLITS,point_dir
from select_model import write_csv
from metrics import GRID


def rows(name):
    with (OUT/name).open() as f:
        return list(csv.DictReader(f))


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def plots(winner,curves):
    fig,axes=plt.subplots(3,3,figsize=(12.6,9.2),sharex=True,sharey=True)
    palette=["#6b7280","#d88908","#007765","#693aa5"]
    for ax,(d,L) in zip(axes.flat,POINTS):
        base="frozen" if d==11 else "joint"
        for k,color,legend in zip(("virtual",base,winner,"closed"),palette,
                                  ("Virtual gap","Current Joint","Selected estimator","Closed gap")):
            group=[r for r in curves if (r["d"],r["L"],r["method"])==(str(d),str(L),k)]
            cov=np.array([float(r["coverage"]) for r in group])
            r=1e6*np.array([float(r["risk"]) for r in group])
            ax.plot(cov,np.where(r>0,r,np.nan),".-",color=color,lw=1.65,label=legend)
            if np.any(r==0):
                ax.scatter(cov[r==0],np.full((r==0).sum(),.07),s=23,marker="v",facecolor="none",edgecolor=color)
        ax.axvline(.8,color="#c9c9c9",ls=":",lw=.85)
        ax.set_title(f"d = {d},  L = {L}",fontsize=11)
        ax.set_yscale("log")
        ax.set_ylim(.05,8000)
        ax.grid(True,which="major",lw=.45,alpha=.4)
    fig.supxlabel("Accepted fraction")
    fig.supylabel("Logical failures per million accepted shots")
    handles,labels=axes.flat[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="upper center",ncol=4,bbox_to_anchor=(.5,.975),frameon=False)
    fig.suptitle("Surface memory at p = 0.005",weight="bold",y=1.00)
    fig.text(.5,.033,"Hollow triangles mark zero observed accepted failures at the display floor.",ha="center",fontsize=9)
    fig.tight_layout(rect=(.023,.05,1,.936))
    fig.savefig(OUT/"risk_coverage.png",dpi=160,bbox_inches="tight")
    fig.savefig(OUT/"risk_coverage.pdf",bbox_inches="tight")
    plt.close(fig)


def report():
    frozen=json.loads((OUT/"freeze.json").read_text())
    winner=frozen["winner"]
    curves=rows("risk_coverage.csv")
    comparisons=rows("comparisons.csv")
    hist=rows("archived_paired.csv")
    validation=rows("leaderboard_expanded.csv")
    validation0=rows("leaderboard_initial.csv")
    tests=(OUT/"logs/simulator_tests").read_text() if (OUT/"logs/simulator_tests").exists() else ""
    plots(winner,curves)
    strata=[]
    checks=[]
    for d,L in POINTS:
        for split in (*SPLITS,"augment","confirm"):
            dest=point_dir(d,L)
            with np.load(dest/f"{split}.npz") as raw,np.load(dest/f"{split}_features.npz") as feat:
                n,fail,ret=int(raw["shots"]),int(raw["failures"]),len(raw["y"])
                assert len(np.unique(raw["ids"]))==ret and np.isclose(raw["weight"].sum(),n)
                assert np.array_equal(raw["y"],raw["obs"]^raw["pred"])
                s=feat["closed"]
                assert len(s)==ret and feat["root"].shape[1]==((d*d-1)//2+7)//8
                strata.append(dict(d=d,L=L,split=split,shots=n,failures=fail,retained=ret,
                    seed=int(raw["seed"]),success_inclusion=(ret-fail)/(n-fail),failure_inclusion=1))
                checks.append(dict(d=d,L=L,split=split,rows=ret,ties=int((abs(s)<=2e-5).sum()),
                    non_tie_decoder_class_disagreement=int((s< -2e-5).sum())))
    write_csv(OUT/"sampling.csv",strata)
    write_csv(OUT/"gap_checks.csv",checks)
    total=sum(r["shots"] for r in strata)
    audit=sum(r["shots"] for r in strata if r["split"] in ("audit","confirm"))
    assert len(strata)==54 and total==60970000 and audit==44820000
    assert {r["method"] for r in validation}>={"wall","student","bagged","joint","multi"}
    assert len(rows("visible_inference_check.csv"))==9
    repo=Path.cwd()
    env={}
    if os.environ.get("CATBOOST_SITE"):
        sys.path.append(os.environ["CATBOOST_SITE"])
    for name in ("numpy","scipy","stim","pymatching","torch","catboost","cascade_postselection","cascade_decoder","qec_benchmark_catalog"):
        m=importlib.import_module(name)
        env[name]=dict(version=str(getattr(m,"__version__","see revision")),origin=m.__file__)
    rev={r.name:subprocess.check_output(["git","-C",str(r),"rev-parse","HEAD"],text=True).strip()
         for r in (repo,repo.parent/"cascade-decoder",repo.parent/"qec-benchmark-catalog")}
    mem=rows("resource_samples.csv") if (OUT/"resource_samples.csv").exists() else []
    rss=max((int(r["campaign_rss_sum_KiB"]) for r in mem),default=0)/1048576
    avail=min((int(r["system_available_KiB"]) for r in mem),default=0)/1048576
    code=Path(__file__).resolve().parent
    files=sorted(p for p in OUT.rglob("*") if p.suffix in (".npz",".pt",".cbm") and p.is_file())
    manifest=dict(base_revisions=rev,platform=platform.platform(),python=sys.version,packages=env,
                  research_code={p.name:sha(p) for p in sorted(code.glob("*")) if p.suffix in (".py",".sh")},
                  physical_inputs={f"d{d}_L{L}":json.loads((point_dir(d,L)/"point/point.json").read_text())["circuit_sha256"] for d,L in POINTS},
                  archive_checkpoint_sha256=sha(ARCHIVE/"d11_joint32/model.pt"),
                  campaign_files_sha256={str(p.relative_to(OUT)):sha(p) for p in files},
                  physical_shots=total,audit_shots=audit,retained=sum(r["retained"] for r in strata),
                  observed_aggregate_RSS_GiB=rss,lowest_observed_MemAvailable_GiB=avail,
                  simulator_tests=tests.splitlines()[-4:])
    (OUT/"manifest.json").write_text(json.dumps(manifest,indent=2))
    def pick(table,d,L,key):
        return next(r for r in table if (r["d"],r["L"],r["method"])==(str(d),str(L),key))
    headings=["| d | L | 評価ショット | 全失敗 | virtual | 現行Joint | 提案 | closed | 提案受理失敗 | closed受理失敗 | 提案 / 長窓virtual |",
              "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    ratios=["| d | L | 提案 / closed | 同・片側95%上限 | nAURC比 | 同・片側95%上限 |",
            "|---:|---:|---:|---:|---:|---:|"]
    def fmt(v):
        v=float(v)
        return f"{v:.2f}" if np.isfinite(v) else "推定不能"
    achieved=0
    for d,L in POINTS:
        dat=[r for r in strata if (r["d"],r["L"])==(d,L) and r["split"] in ("confirm","audit")]
        cur=pick(comparisons,d,L,"frozen" if d==11 else "joint")
        c=pick(comparisons,d,L,winner)
        vi=pick(comparisons,d,L,"virtual")
        values=[float(r)*1e6 for r in (vi["risk80"],cur["risk80"],c["risk80"],c["closed_risk"])]
        headings.append(f"| {d} | {L} | {sum(r['shots'] for r in dat):,} | {sum(r['failures'] for r in dat):,} | "
                       +" | ".join(f"{r:.2f}" for r in values)
                       +f" | {float(c['accepted_failures']):.1f} | {float(c['closed_failures']):.1f} | {fmt(c['long_ratio'])} |")
        ratios.append(f"| {d} | {L} | "+" | ".join(fmt(c[key]) for key in
                      ("ratio","ratio_upper_one_sided95","area_ratio","area_ratio_upper_one_sided95"))+" |")
        achieved+=c["passes_both"]=="True"
    archive=["| L | virtual | Caliper | Joint凍結 | 提案 | closed |","|---:|---:|---:|---:|---:|---:|"]
    for L in (4,6,11):
        sub=[r for r in hist if r["L"]==str(L) and float(r["coverage"])==.8]
        archive.append(f"| {L} | "+" | ".join(f"{float(next(r['risk'] for r in sub if r['method']==k))*1e6:.2f}" for k in
                       ("virtual","caliper","d11_joint32","frozen_candidate","closed"))+" |")
    operating=[r for r in rows("frozen_policy.csv") if r["method"]==winner and float(r["coverage"])==.8]
    spec=dict(method=winner,risk_direction="lower is safer",component_logit_weights={"wall":.45,"multi":.30,"cnn":.25}
              if winner=="wall_multi" else {}, cnn={"11":"archived d11_joint32","13":"transfer_d13.pt","15":"transfer_d15.pt"},
              bit_order="little", fixed_coverage_policies=operating)
    (OUT/"estimator.json").write_text(json.dumps(spec,indent=2))
    diagnosis=rows("diagnosis.csv")
    num=sum(float(r["candidate_failures_rejected_by_closed"]) for r in diagnosis)
    den=sum(float(r["accepted_failures"]) for r in diagnosis)
    mismatch_fail=sum(float(r["candidate_accepted_failures_hidden_mismatch"]) for r in diagnosis)
    exposures={(r["d"],r["L"]):int(r["shots"]) for r in curves}
    mismatch_all=sum(float(r["candidate_accepted_hidden_mismatch_fraction"])*exposures[r["d"],r["L"]] for r in diagnosis)/audit
    balanced=rows("joint_balanced_comparison.csv")
    balanced_table=["| d | L | Joint（旧学習目的） | 提案 |","|---:|---:|---:|---:|"]
    for d,L in POINTS:
        br=next(r for r in balanced if (r["d"],r["L"])==(str(d),str(L)) and float(r["coverage"])==.8)
        cr=pick(comparisons,d,L,winner)
        balanced_table.append(f"| {d} | {L} | {1e6*float(br['risk']):.2f} | {1e6*float(cr['risk80']):.2f} |")
    leader="\n".join(f"| {i+1} | {r['method']} | {float(r['mean_nAURC']):.4f} |" for i,r in enumerate(validation[:8]))
    summary=f"""# Surface code 開窓ポストセレクションのローカル実験

独立検証で採択した推定器は **{winner}**。新規の物理ショット {total:,} 件のうち、最終評価は {audit:,} 件。受理率80%のリスク比と受理率70〜95%の正規化AURC比について、closed gap に対する片側95%上限がともに1.10以下となり、事象数条件も満たしたのは **{achieved}/9条件**。

## 同一ショットの比較

値は受理率80%での**受理100万ショットあたりの論理失敗数**。小さい方が良い。現行Jointは d=11 が配布済み凍結版、d=13,15 が距離ごとに3つの窓長で共同学習した同一アーキテクチャ。d=11 の新規学習版を含む全手法はCSVに収録。受理失敗数は同点での無作為受理の期待件数。

{chr(10).join(headings)}

仮想終端と真の終端は同じ物理ショット・同じ固定MWPM失敗ラベルで比較した。長窓virtualとの比は各距離の L=d を分母にする。窓長が異なる行は物理回路の継続時間と無選別時の失敗率も異なる。比較CSVには各条件の無選別失敗率で割った値と、長窓比の区間もある。

![受理率と論理失敗率](risk_coverage.png)

## 非劣性の判定

比は提案 / closed。両指標に同じ物理ショットを用い、各再標本内で受理率のしきい値を求め直した。closedの観測失敗が0件の場合の比は推定不能。比較判定は両側の受理失敗が20件以上の条件に限定した。0件に対する凍結運用しきい値の保守的上限は [frozen_policy.csv](frozen_policy.csv) に記録した。

{chr(10).join(ratios)}

閉じた終端を使うと、提案器が受理した失敗のうち **{num:.1f} / {den:.1f} 件**が棄却対象に入った（評価ショット数で合算、同点は期待件数）。[条件別の受理の重なり](diagnosis.csv) と [現行Joint・virtualとの差のpaired区間](improvements.csv) を収録した。仮想終端が実際の終端チェック列と1ビット以上異なった割合は、提案器の受理全体で {100*mismatch_all:.1f}%、受理した失敗では {mismatch_fail:.0f}/{den:.0f} 件だった。次に改善すべき候補は、同じ可視シンドロームの条件下で競合する終端の相対確率を学習する部分である。今回の比較から可視情報だけで達成できる最適値の下限は決まらない。

## 過去のCaliperデータ

d=11、各300万物理ショット。保存済みseedから物理終端を復元し、保存対象の可視ビット・行ID・失敗ラベルを全行照合した。同じ保存行に今回の採択済み推定器を適用。数値は受理率を正確に80%にそろえたときの失敗数 / 100万受理。過去報告のvalidationしきい値固定の表とは受理率の定義が異なる。Caliperはアーカイブの B18/b6/M30。d=13,15 で同条件のキャッシュは確認できなかった。

{chr(10).join(archive)}

## モデル探索

初期学習は各条件22万ショット。追加学習には計1,255万ショットを取得した。第1回の最小平均nAURCは {validation0[0]['method']} の {float(validation0[0]['mean_nAURC']):.4f}。比較やモデル選択には各条件10万の専用検証ショットを使用。最終版の上位は以下の通り。

| 順位 | 手法 | 平均nAURC |
|---:|---|---:|
{leader}

- **aggregates / boundary** は可視イベントの時間・空間集約とvirtual gapを使用。boundaryは終端のチェックを有限コストで反転可能にしたクラス間コスト差と、終端近傍だけ重みを下げたgapを加えた。
- **multi** は相関ありのクラス拘束マッチングと、辺重みを決定論的に摂動した3つの仮想終端を使用。各終端のgap・最小コスト・元の仮想終端との距離をCatBoostで固定デコーダの失敗に対応づけた。
- **student / wall / wall_student** はclosed gapから学ぶ訓練専用のsoft target、または仮想終端でクラス間の最小訂正経路が異なる領域の位置・重みを追加。**bagged** は特徴、深さ、学習部分集合、soft targetの混合割合が異なる4つの浅い木モデルのlogit平均。CNNとの混合候補も同じ検証セットで評価した。
- 距離別Jointは32チャネル・6ブロック、隠れチェック数は60/84/112。初期700更新の後、追加データで900更新。d=13,15 の履歴長とチェック座標は各距離のものを用いた。別候補のtransferはd=11の空間フィルタを引き継ぎ、時間フィルタを終端基準で揃えて350更新した。凍結d=11は旧重みそのもの。
- 採択したwall_multiの推論スコアは、wallのlogitを45%、multiを30%、CNNを25%とした加重和。CNNはd=11では旧凍結版、d=13,15ではtransfer。各条件の受理率80%運用しきい値は [estimator.json](estimator.json) にある。
- 追加アブレーションでは終端だけに作用する物理DEM機構から12通りの擬似終端を生成した。4条件すべてで既存のmultiに0.25の比率で混合した際の検証nAURCが上昇し、最終候補から除外した。生の検証結果は [実験ログ](logs/terminal_trial) にある。

AMEX優勝解の時系列集約と木モデルを可視シンドロームの集約に応用し、G2NetとHMSの上位解を参考に特徴の異なる推定器の融合を検証した。重みの候補は検証段階で比較した。[AMEX 優勝実装](https://github.com/jxzly/Kaggle-American-Express-Default-Prediction-1st-solution)・[G2Net 2位実装](https://github.com/analokmaus/kaggle-g2net-public)・[HMS 3位実装](https://github.com/darraghdog/kaggle-hms-3rd-place-solution)。隠れ終端の複数候補を扱うQEC側の参照は [Caliper](https://arxiv.org/html/2610.06828v1)。

## Jointの学習目的に対する感度

元のJoint学習コードにある、クラス均衡ミニバッチ上の事前オッズ補正BCEと条件付きmismatch補助損失でも、3距離それぞれを学習した。提案器を固定した後に追加した比較用対照であり、モデル選択には使っていない。trainとaugmentで1,200更新、batch 96。400更新ごとの3チェックポイントからselectで選び、同じauditで評価した。アーカイブの4,500更新・batch 512より小さい学習量である。上表の主比較は当初指定した母集団重み付き学習レシピを使う。

{chr(10).join(balanced_table)}

[旧学習目的で再学習したJointの全曲線と対比較区間](joint_balanced_comparison.csv)

## 再現条件と統計

- Catalog の rotated surface、Z memory、p=0.005。Lを切り上げ、11は4/6/11、13は5/7/13、15は5/8/15。直後のdestructive Z measurementを理想化するため最終測定直前の読出し反転を除いた。先行するノイズ付き回路はcatalog通り。
- failure は全手法共通で、全シンドロームから得たnative MWPMのraw observable予測と実際のobservableのXOR。closedはその予測に対する符号付きクラス間コスト差。絶対値版も保存し、非同点クラス不一致を [gap_checks.csv](gap_checks.csv) に記録した。
- 6つの互いに独立な収集trancheは回路・seed・ローカルshot IDで識別できる。失敗を全件、成功を一定数だけ無作為保存した。設計重みで母集団riskを推定。成功の抽出率と各trancheのショット数・失敗数は [sampling.csv](sampling.csv) にある。
- 規定の9受理率について同一coverageの順位曲線と、独立calibrationでしきい値と同点受理確率を固定した実運用曲線を保存した。nAURCは0.70〜0.95のrisk / 無選別失敗率の台形積分値を0.25で割ったもの。
- paired bootstrap は2,000回。各trancheで物理失敗総数を二項再標本化し、保存した各クラス内で同じ行を全手法に対して再標本化した。5%尾部の期待反復数は100。長さの異なる回路どうしは独立再標本化。少数事象でbootstrapの精度は限られる。凍結policyの上限は、受理かつ失敗の二項上限と、成功時受理率・無選別失敗率の二項区間を用いた保守的な片側95%上限。
- 追加取得量はauditのスコアと失敗の関係を見る前に固定し、選択規則とモデル重みを [freeze.json](freeze.json) に保存した。最終評価後にモデルを選び直す操作は含まない。全9条件を一括で判定する規則は18指標すべての通過。表の区間はpointwise。
- RAM使用を抑えるため、物理サンプリングは2,048ショット単位。detector/hiddenはpacked bytesで保存し、matching・CNNは32〜64行単位で展開した。監視期間に識別した研究プロセスのRSS合計の最大は {rss:.2f} GiB、マシン全体の最小MemAvailableは {avail:.2f} GiB。RSS合計は共有ページを重複計上し得る。監視開始前の工程は個別プロセスのログに記録した。

## ファイル

- [全手法のrisk–coverage](risk_coverage.csv)、[凍結しきい値](frozen_policy.csv)、[同一ギャップ・長窓との対比較と区間](comparisons.csv)
- [旧Caliperと全旧モデルの同一行比較](archived_paired.csv)、[旧Caliperとの対比較区間](archive_comparisons.csv)
- [検証全結果](validation_expanded.csv)、[確率較正とreliability bins](calibration.csv)、[可視ビットだけの推論照合・CPU時間](visible_inference_check.csv)
- [データ・モデル・コードのハッシュとimport元](manifest.json)、[メモリ観測値](resource_samples.csv)。各条件のサブディレクトリには再解析用packed shots、スコア、重み、bootstrapの標本を収録した。
"""
    (OUT/"REPORT.md").write_text(summary)
    (OUT/"completed.json").write_text(json.dumps(dict(winner=winner,conditions=9,passing=achieved,shots=total,audit=audit),indent=2))


if __name__=="__main__":
    report()
