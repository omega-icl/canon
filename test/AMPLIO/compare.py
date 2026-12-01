#!/usr/bin/env python3
"""Compare the model read by mc::AMPLIO (AMPL MP) with ASL's own view and evaluation of the same .nl file.
usage: compare.py asl.txt mp.txt  -> prints a one-line verdict and the first discrepancies"""
import sys, math

INF = 1e30
EQ, LE, GE = 0, 1, 2

def num(s):
    return float('nan') if s == 'nan' else float(s)

def clip(v, lower):
    if math.isinf(v):
        return -INF if lower else INF
    return v

def close(a, b, rtol=1e-9, atol=1e-9):
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    if math.isinf(a) or math.isinf(b):
        return a == b
    return abs(a - b) <= atol + rtol * max(abs(a), abs(b))

def parse(path):
    d = dict(V={}, C={}, CN={}, K={}, F={}, G={}, H={}, DO={}, DC={}, DH={}, O=None, L=None, err=None)
    for line in open(path):
        t = line.split()
        if not t:
            continue
        k = t[0]
        if k == 'ERROR':
            d['err'] = line.strip()
        elif k == 'V':
            d['V'][int(t[1])] = (num(t[2]), num(t[3]), int(t[4]), None if t[5] == 'none' else num(t[5]), ' '.join(t[6:]))
        elif k == 'C':
            d['C'][int(t[1])] = (num(t[2]), num(t[3]), ' '.join(t[4:]))
        elif k == 'CN':
            d['CN'][int(t[1])] = ' '.join(t[2:])
        elif k == 'K':
            d['K'][int(t[1])] = int(t[2])
        elif k == 'O':
            d['O'] = (int(t[1]), int(t[2]))
        elif k == 'L':
            d['L'] = (int(t[1]), int(t[2]))
        elif k == 'F':
            d['F'][int(t[1])] = num(t[2])
        elif k in ('G', 'H'):
            d[k][(int(t[1]), int(t[2]))] = num(t[3])
        elif k == 'DO':
            d['DO'][int(t[1])] = num(t[2])
        elif k in ('DC', 'DH'):
            d[k][(int(t[1]), int(t[2]))] = num(t[3])
    return d

def main(fa, fm):
    a, m = parse(fa), parse(fm)
    bad = []
    if a['err'] or a['L'] is None:
        if m['err']:
            print('BOTH REFUSE   ASL:', (a['err'] or open(fa).read().strip().splitlines()[-1]), '| MP:', m['err'][6:]); return 0
        print('ASL could not read, MP did:', a['err']); return 2
    if m['err']:
        why = 'logical' if a['L'][0] else ('complementarity' if a['L'][1] else 'other')
        print('MP REFUSED (%s; ASL: %d logical, %d complementarity rows):' % (why, a['L'][0], a['L'][1]), m['err'])
        return 0 if why != 'other' else 1
    nv = len(a['V'])
    if len(m['V']) != nv:
        bad.append('variables: ASL %d, MP %d' % (nv, len(m['V'])))
    notes = set()
    for i in range(min(nv, len(m['V']))):
        la, ua, ta, xa, na = a['V'][i]
        lm, um, tm, xm, nm = m['V'][i]
        if not close(clip(la, True), lm) or not close(clip(ua, False), um):
            bad.append('bounds of variable %d: ASL [%g,%g], MP [%g,%g]' % (i, la, ua, lm, um))
        if ta != tm:
            bad.append('type of variable %d: ASL %d, MP %d' % (i, ta, tm))
        if xa is None and xm is not None:
            if xm != 0:
                bad.append('initial value of variable %d: none in file, MP %g' % (i, xm))
            notes.add('MP gives zeros as initial point where the file has none')
        elif xa is not None and xm is None and xa == 0:
            notes.add('file has an all-zero or partly zero initial point segment: ASL zeros, MP none')
        elif xa is not None and (xm is None or not close(xa, xm)):
            bad.append('initial value of variable %d: ASL %s, MP %s' % (i, xa, xm))
        if na != nm and not (na == '_svar[%d]' % (i+1) and nm == 'x%d' % i):
            bad.append('name of variable %d: ASL %s, MP %s' % (i, na, nm))
    # expected stored constraints from the ASL rows
    expected = []  # (row, type, sign, shift)
    for i in range(len(a['C'])):
        lb, ub, name = a['C'][i]
        lb, ub = clip(lb, True), clip(ub, False)
        if m['CN'].get(i) != name and not (name == '_scon[%d]' % (i+1) and m['CN'].get(i) == 'c%d' % i):
            bad.append('name of row %d: ASL %s, MP %s' % (i, name, m['CN'].get(i)))
        if lb == ub or (abs(lb - ub) <= 1e-15 * max(abs(lb), abs(ub))):
            expected.append((i, EQ, 1., -lb))
        else:
            if lb > -INF:
                expected.append((i, GE, 1., -lb))
            if ub < INF:
                expected.append((i, GE, -1., ub))
    if len(expected) != len(m['K']):
        bad.append('stored constraints: expected %d from the ASL rows, MP %d' % (len(expected), len(m['K'])))
    for j, (i, typ, sg, sh) in enumerate(expected[:len(m['K'])]):
        if m['K'][j] != typ:
            bad.append('type of constraint %d (row %d): expected %d, MP %d' % (j, i, typ, m['K'][j]))
    # objective
    no, sense = a['O']
    mo, msense = m['O']
    if min(no, 1) != mo:
        bad.append('objectives: ASL %d, MP %d' % (no, mo))
    elif no and sense != msense:
        bad.append('objective sense: ASL %d, MP %d' % (sense, msense))
    nval = 0
    for k, fa_ in a['F'].items():
        fm_ = m['F'].get(k, float('nan'))
        nval += 1
        if not close(fa_, fm_):
            bad.append('objective at point %d: ASL %.17g, MP %.17g' % (k, fa_, fm_))
    for k in sorted({k for (k, _) in a['G'].keys()}):
        for j, (i, typ, sg, sh) in enumerate(expected):
            body = a['G'][(k, i)]
            want = sg * body + sh if not math.isnan(body) else body
            got = m['H'].get((k, j), float('nan'))
            nval += 1
            if not close(want, got):
                bad.append('constraint %d (row %d) at point %d: expected %.17g, MP %.17g' % (j, i, k, want, got))
    # first derivatives at point 0
    nder = 0
    keys = set(a['DO']) | set(m['DO'])
    if any(math.isnan(v) for v in a['DO'].values()):
        keys = set(); notes.add('ASL could not differentiate some function at point 0')
    for c in keys:
        nder += 1
        if not close(a['DO'].get(c, 0.), m['DO'].get(c, 0.), 1e-8, 1e-8):
            bad.append('d objective / d x%d: ASL %.17g, MP %.17g' % (c, a['DO'].get(c, 0.), m['DO'].get(c, 0.)))
    arow = {}
    for (i, c), v in a['DC'].items():
        arow.setdefault(i, {})[c] = v
    mrow = {}
    for (j, c), v in m['DH'].items():
        mrow.setdefault(j, {})[c] = v
    for j, (i, typ, sg, sh) in enumerate(expected):
        ga, gm = arow.get(i, {}), mrow.get(j, {})
        if any(math.isnan(v) for v in ga.values()):
            notes.add('ASL could not differentiate some function at point 0'); continue
        for c in set(ga) | set(gm):
            nder += 1
            va = sg * ga.get(c, 0.)
            vm = gm.get(c, 0.)
            if not close(va, vm, 1e-8, 1e-8):
                bad.append('d constraint %d (row %d) / d x%d: expected %.17g, MP %.17g' % (j, i, c, va, vm))
    tag = 'OK' if not bad else 'MISMATCH (%d)' % len(bad)
    print('%s  vars %d  rows %d -> constraints %d  values %d  derivatives %d%s' % (
        tag, nv, len(a['C']), len(m['K']), nval, nder, ('  [' + '; '.join(sorted(notes)) + ']') if notes else ''))
    for b in bad[:12]:
        print('   ', b)
    return 0 if not bad else 1

if __name__ == '__main__':
    sys.exit(main(sys.argv[1], sys.argv[2]))
