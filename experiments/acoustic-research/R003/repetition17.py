"""Recorded user decision, 2026-12-18 02:04 China. Distinguish acceptance from research goal."""
import math
VERSION='dec18-real-p95-12'
def criteria(people,pairs,coverage,median,p95,drift):
    finite=all(math.isfinite(float(v)) for v in [people,pairs,coverage,median,p95,drift])
    checks=dict(finite=finite,people=bool(people>=12),pairs=bool(pairs>=24),coverage=bool(.90<=coverage<=1),
       median=bool(0<=median<=3),p95=bool(0<=p95<=12),drift=bool(abs(drift)<=2))
    ok=all(checks.values())
    return dict(stability_protocol=VERSION,acceptance_p95=12.,optimization_p95=8.,repeat_checks=checks,
          pass_study_targets=bool(ok),optimization_met=bool(ok and p95<=8.))
def record(data):
    if data.get('valid_pairs',0)<2:
        return dict(stability_protocol=VERSION,pass_study_targets=False,optimization_met=False,reason='insufficient_pairs')
    return criteria(data['speakers_valid'],data['valid_pairs'],data['coverage'],data['absolute_median'],data['absolute_p95'],data['signed_mean'])
