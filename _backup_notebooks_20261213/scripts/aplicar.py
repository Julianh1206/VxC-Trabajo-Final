import json, sys, os, glob, uuid, hashlib
D = os.path.dirname(os.path.abspath(__file__))
HW = sys.argv[1]
for t in sorted(glob.glob(os.path.join(D, 't0*.py'))):
    g = {}; exec(open(t, encoding='utf-8').read(), g)
    p = os.path.join(HW, g['NB'])
    raw = open(p, encoding='utf-8').read()
    nb = json.loads(raw)
    for i, txt in g['C'].items():
        c = nb['cells'][i]
        assert c['cell_type'] == 'markdown', (g['NB'], i)
        c['source'] = txt.splitlines(keepends=True)
    if not any(c['cell_type']=='markdown' and ''.join(c['source']).startswith('## Referencias') for c in nb['cells']):
        nb['cells'].append({'cell_type':'markdown','id':uuid.uuid4().hex[:8],'metadata':{},
                            'source':g['REFS'].splitlines(keepends=True)})
    else:
        for c in nb['cells']:
            if c['cell_type']=='markdown' and ''.join(c['source']).startswith('## Referencias'):
                c['source']=g['REFS'].splitlines(keepends=True)
    ind = 2 if raw.startswith('{\n  "') else 1
    out = json.dumps(nb, indent=ind, ensure_ascii=False) + ('\n' if raw.endswith('\n') else '')
    open(p, 'w', encoding='utf-8').write(out)
    print('ok', g['NB'], len(g['C']), 'celdas')
