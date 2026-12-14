"""make_tables.py -- markdown tables of the audit suites (audit/out/*.json)."""
import json, os
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out')
SU = ['m_sweep', 'n0_b0_x0', 'log_adjacent', 'range_limits', 'extreme_scales', 'transitions', 'kappa_max', 'cap']
f = lambda v, fmt='{:.3g}': '-' if v is None else fmt.format(v)
lines = ['| Suite | Inputs | Accepted | Exceptions | Err>Est | max Err/Est | Normal: max / median / p95 (eps) | Subnormal: n / max (eps) | False OF | False UF | Rejected normal | `range` | Unreliable ref. | t (s) |',
         '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
total = 0
for s in SU:
    for r in json.load(open(os.path.join(D, s + '.json'))):
        nm, sb = r['normal'], r['subnormal']; total += r['inputs']
        lines.append(f"| {r['suite']} | {r['inputs']} | {r['accepted']} | {r['exceptions']} | {r['errors_above_estimate']} | {f(r['max_err_over_est'], '{:.2f}')} | "
                     f"{f(nm['max_eps'])} / {f(nm['median_eps'])} / {f(nm['p95_eps'])} | {sb['accepted']} / {f(sb['max_eps'])} | {r['false_overflow']} | {r['false_underflow']} | "
                     f"{r['rejected_normal_in_range']} | {r['range_uncertain']} | {r['unreliable_reference']} | {r['time_s']} |")
lines.append(f'\nTotal inputs: {total}\n\n### Branch distribution\n')
for s in SU:
    for r in json.load(open(os.path.join(D, s + '.json'))):
        lines.append(f"- {r['suite']}: " + ', '.join(f'{k} {v}' for k, v in sorted(r['branches'].items())))
open(os.path.join(D, 'suites_tables.md'), 'w').write('\n'.join(lines) + '\n'); print('\n'.join(lines))
