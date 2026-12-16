"""Run after compare_A.py --audit. Abort report if scientific estimates differ."""
from run_A import *
R=V/'results'
q=json.loads((R/'a_comparison.json').read_text())
assert len(q)==len(list((OLD/'results').glob('*.json')))
timing={r['script']:r['seconds'] for r in map(json.loads,(L/'timing.jsonl').read_text().splitlines()) if r['rc']==0}
def fmt(k,v):
    assert v.get('same_nan_positions') and v['max_abs_diff']<1e-9 and all(x.endswith(('_utc','_sec')) for x in v['other_mismatches']), (k,v.get('other_mismatches',[])[:4])
    return f"| {k} | {v['n_keys']} | {v['max_abs_diff']:.2g} | {v['nan_count'][0]} | {', '.join(v['clock_mismatches']+v['other_mismatches']) or '无'} |"
rows='\n'.join(fmt(k,v) for k,v in q.items())
times='\n'.join(f'| {k} | {v:.1f} |' for k,v in timing.items())
def write(name,s):
    (V/(name+'.md')).write_text(s,encoding='utf8')
write('STATUS_A_repro',f"""# A 独立复现

完成于 {now()}。从空结果目录启动，未读取旧折缓存。复制 28 个顶层 Python 源文件（不复制字节码），路径变更见 logs/paths_only.diff。新建 venv，共享已安装只读包，版本见 logs/versions.txt，未宣称跨平台复现。生产哈希种子 0，只有原脚本内的对照探针另用 1。全部旧输入的初始哈希见 logs/v11_inputs.sha256.json。每次命令的返回码和实际起止时刻在 logs/timing.jsonl。所有重训格点按原脚本运行。

## 对审阅意见的裁定

- F2 确认。按两位小数在旧 JSON 全文逐叶检索，任务书 9 个值及 B5a 的 136.71 均无对应含义。79.56 命中 14 d、k=2 同配合比中位降幅，107.18 为 UCI 3 d、k=2 的对数 B2 区间下限，136.71 为 UCI 3 d、k=5 的 B3。见 results/a_f2.json。旧稿 P1 与 P2 不共用同一子集，勘误分别还原。
- F3 确认主单元，否认对全部样本量的推广。v11_1_e4_external.json 中 corpora → 数据库 → horizons → 7d → distinct_mix → k3 → methods → mix_equal_MSE，GXRB 的 B1b、G、BMA 为 85.14、91.55、104.70，USDOT 为 92.58、106.25、112.06。k=5、10 亦如此。k=1 两库 G 均低于 B1b，k=2 GXRB 的 G 也较低。原评语的 79.2 是 GXRB 抽样等权结果。
- 三、1 确认。cahm_core.py 第 1168–1188 行取所给网格中首次分到 3 d 的点。exp_v11_1_e3_e4_e4b.py 第 312–388、643–656 行此前使用同一全 7 d 分配及相同抽样，不能充当独立验证。另查 USDOT 原始 T1，n=10、14、20 的 BMA 混测为 99.93、94.05、94.67，BMA 全 7 d 为 101.56、97.43、98.09，均按抽样等权。旧表较低的 88.07、87.04、87.14 来自 G 全 7 d。不能据此断言 BMA 混测在 USDOT 变差。
- 三、6 确认 UCI 小样本异常，否认由评估集重合完全解释。参见 code/a_b4.py、results/a_b4.json、logs/b4_notes.md。外部 B4 对缺少配对的校准键改从 28 d 重抽，却仍保留早龄评估行。k=3 时 23/200 抽有重合。删除两套校准键后，差值从 +6.84 变为 +6.91。用共同的双龄池重抽相同校准配合比、相同评估行后，28 d 对 7 d 为 82.04 对 77.08。按行分解，跨抽样平均误差的平方增加约 5.65，抽样方差减少约 0.70。28 d 修正后平均高估 1.88 MPa，7 d 低估 0.45 MPa。k=10 时方向反转。B4 属经验参照，不是上界。

## 其他复核发现

B5a 只在外层首次划分的一份训练子集内选择一次权重 10（exp_e2_main_benchmark.py 第 88–134、238–241 行），60 个研究参与选择，后续折可能有选择样本重用。折内基础模型和跨龄协方差另行训练。B5b 和 B6_to 也只出现在缩减子集中。v11.0 与 v11.1 的同配合比随机键前缀不同，后续统一采用 v11.1 的键。E4 的 200 次重抽和 E4b 的固定整组留出不存在 100 个独立训练折。原始 BCCD 8979 条、260 篇，清洗文件与历史项目 SHA 相同，见 logs/legacy_cleaning.md。

## 逐文件结果

除 data_audit 与 external_d4_audit 两份冻结输入清单供旧审计脚本读取，其他均重新生成。清单仅做文件同一性检查，未重新采集旧库，也未检查被排除的三个库。所有非有限值位置与类型逐路径核对。时钟项另列，包含时钟的最大差和不一致完整键表见 results/a_comparison.json。NaN 保留在历史副本中，不作为有效结果。

| JSON | 叶数 | 最大数值差（不计时间） | NaN 数 | 不同键 |
|---|---:|---:|---:|---|
{rows}

| 脚本 | 墙钟时间 s（部分并行） |
|---|---:|
{times}
""")
write('PREREG_v11_1_ERRATUM',f"""# Addendum to section 1 of the locked v11.1 amendment

{now()}. The two original protocols and their digests remain unchanged. Decimal matches in unrelated cells are catalogued in results/a_f2.json. The estimates below follow the regenerated v11.0 endpoints and the five-comparison family in audit_v11.json. Differences are model minus comparator in MPa².

| Legacy statement | Correct entry | Location and interpretation |
|---|---|---|
| BCCD local 79.56 vs 149.49 | 78.3165 vs 168.9884 | E2 distinct_mix_full_20x20, 7d_k3, CAHM and B0. P1 difference −90.6719. |
| B2_log 89.91 and B5a 136.71, all adjusted p below .005 | Local 75.9479, B0 165.4455, B2_log 81.2330, B1b 99.0032, B5a 106.2059 | E2 distinct_mix_matched_with_retraining, 7d_k3. P2 local minus B2_log −5.2850 [−13.4539, 2.5785], raw .189, Holm .296. No superiority or formal equivalence. |
| UCI 64.08 vs 96.46 | 98.7578 vs 174.3062 | E4 UCI 7d_k3, equal mixture weight, −75.5483 |
| GXRB 113.94 vs 107.18 | 125.5032 vs 112.4899 | E4 GXRB 7d_k3, +13.0133 |
| USDOT 136.12 vs 121.22 | 128.9796 vs 121.1832 | E4 USDOT 7d_k3, +7.7964 |
| All 11 holdouts passed | All 11 eligible 7 d comparisons with B0 favoured L at nominal .05 | E4b groups overlap across axes. At 3 d two eligible groups missed the nominal criterion. No test of joint superiority. |
| Local mechanism established and global model universally preferable | The reported variance components reproduce for the common-feature fit. These diagnose confounding, without identifying the underlying source of the external errors. | E7 is exploratory. B1b has lower errors than G in two primary external cells. The G specification has seven covariance parameters and one fitted mean. L has ten covariance parameters plus its mean. The local kernel itself is a separable product. |
| Pilot values for BMA and chemical extension | The pilot script exists, but no matching machine-readable pilot results are in the frozen output directory. | Treat them as development history only. No pilot number enters the revised results. |

E4 refers to e4_external_validation.json, corpora → domain → horizons → 7d → distinct_mix → k3 → methods → mix_equal_MSE. The older headline values use draw averages. STATUS_R3_experiments.md gives the relevant paired differences. The protocol specifies a mixture bootstrap. It does not unambiguously define the external point weighting. We follow the paired equal-mixture calculation and report draw averages separately.

Prior inspection of both component models on each external dataset precludes independent confirmation of their subsequent average. The same BCCD studies were used in the pilot and follow-up. The USDOT mixed-age outcome had also been inspected. These analyses are exploratory irrespective of whether the combined predictor had been executed before the amendment.
""")
write('EVIDENCE_LEVELS',"""# Evidence levels and permissible interpretations

| Level | Estimate and location | Scope |
|---|---|---|
| Confirmatory, historical | P1, P2 in e2_main_benchmark.primary_endpoints_bccd, P3 in e4_external_validation.corpora, five Holm values in audit_v11 | Local model, day 7, k=3. Full P1 and reduced matched P2 as implemented. P2 departed from intended replication and tuning. P3 inference is conditional on each dataset. |
| Exploratory / post hoc | E7, all historical G, BMA, fixed blends, alternative L, finite-population coefficients and diagnostics, comparisons with additive B2 and B3, E4b with BMA | c_bccd, c_external, c_e4b, v11_1_e2, v11_1_e5. BCCD repeated studies and the three historical datasets were available during development. |
| Exploratory / post hoc | T1 and T2 including USDOT, empirical optima, projection and budget decompositions, trend tests and rate intervals | c_allocation, c_trends, a_b4. Conditional derivations are mathematical identities. Empirical optima use outcomes and are descriptive benchmarks. |
| Descriptive | Counts, boundary hits, all subgroups with fewer than eight studies, historical E0, E1, E3, E4b and E6 summaries, calibration and uncertainty diagnostics | data_audit, external_d4_audit, e0–e6. Prespecified secondary analyses remain secondary. Small groups receive no tests in the report. |
| Confirmatory only if eligible | D primary contrasts from the new local lock, d_confirmatory.endpoints | Requires at least 15 distinct eligible studies. If fewer, both contrasts are descriptive. D secondary and retrospective diagnostics are descriptive. |
""")

