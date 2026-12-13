import json, sys, os, glob, re
HW, BK = sys.argv[1], sys.argv[2]
emo = re.compile('[\U0001F300-\U0001FAFF☀-➿⭐⏱⏰]')
for p in sorted(glob.glob(os.path.join(HW, '*.ipynb'))):
    n = os.path.basename(p); a = json.load(open(p)); b = json.load(open(os.path.join(BK, n)))
    ca = [c for c in a['cells'] if c['cell_type'] != 'markdown']
    cb = [c for c in b['cells'] if c['cell_type'] != 'markdown']
    same = ca == cb
    md = [''.join(c['source']) for c in a['cells'] if c['cell_type']=='markdown' and not ''.join(c['source']).startswith('## Referencias')]
    t = '\n'.join(md)
    hits = re.findall(r'(?i)\b(clase \d|clases \d|taller|diap)\w*', t)
    print(n, 'codigo_igual=', same, 'celdas', len(b['cells']), '->', len(a['cells']), 'emojis=', len(emo.findall(t)), 'menciones=', hits[:5])
