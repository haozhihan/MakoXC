"""Average speedups of the README, from the timings in this folder.  python benchmarks/summary.py   needs no GPU"""
import json, os
from statistics import mean
HERE = os.path.dirname(os.path.abspath(__file__)); SYSTEMS = 'w60', 'w120', 'gly30', 'gly60', 'gly100'
rows = lambda name: [json.loads(l) for l in open(os.path.join(HERE, name + '.jsonl'))]
show = lambda what: ' | '.join(f'{n} {mean(x):.2f} ({min(x):.2f}-{max(x):.2f}, {len(x)} systems)' for n, x in what.items())

xc = rows('a100_b3lyp')
for b in ('svp', 'tzvp', 'qzvp'):
    R = [r for r in xc if r['basis'] == 'def2-' + b and r['mol'] in SYSTEMS and 'mako' in r]
    print(b, '|', show({'GPU4PySCF, faster path': [min(r['gpu4pyscf_dm'], r['gpu4pyscf_mo']) / r['mako'] for r in R], 'GPU4PySCF, orbital path': [r['gpu4pyscf_mo'] / r['mako'] for r in R],
                        'GauXC': [r['gauxc'] / r['mako'] for r in R if 'gauxc' in r]}))
R = [r for r in xc if r['mol'] in SYSTEMS and 'dexc' in r]
print('largest difference from GPU4PySCF: E_xc %.1e Eh, V %.1e' % (max(abs(r['dexc']) for r in R), max(r['dv'] for r in R)))
for r in xc:
    if 'scf' in r: print(f"XC step in a real SCF, {r['mol']}/{r['basis']}: {r['scf']:.3f} -> {r['scf_mako']:.3f} s, {r['scf'] / r['scf_mako']:.1f}")
for b in ('svp', 'tzvp'):
    R = [r for r in rows('a100_skala') if r['basis'] == 'def2-' + b]; net = [100 * r['network'] / r['mako'] for r in R]
    print('Skala', b, '|', show({"Skala's own integration": [r['native'] / r['mako'] for r in R], 'the same without the network': [(r['native'] - r['network']) / (r['mako'] - r['network']) for r in R],
                                 'GauXC': [r['gauxc'] / r['mako'] for r in R if 'gauxc' in r]}), f'| network {min(net):.0f}-{max(net):.0f}% of the time')
