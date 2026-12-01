"""Rebuild docs/index.html from build/templates: runs every script and embeds its code and real output.
Usage (from the repo root): python build/build.py"""
import html, importlib.util, json, pathlib, re, subprocess, sys, tempfile
ROOT = pathlib.Path(__file__).resolve().parents[1]; B = ROOT / "build"
CODE = json.loads((B / "code_map.json").read_text())
TPL = ['t0_head.html', 't1_part1.html', 't2_part2.html', 't3_part2b.html', 't4_part3.html', 't5_script.html']
src = ''.join((B / "templates" / t).read_text() for t in TPL)
tmp = pathlib.Path(tempfile.mkdtemp()); pdf = tmp / "bordereaux.pdf"
subprocess.run([sys.executable, str(ROOT / "code/_sample/make_pdf.py"), str(pdf)], check=True)
def path(name, ext=".py"):
    p = CODE.get(name) or CODE.get(name + ext)
    return ROOT / p if p else next(ROOT.joinpath("code").rglob(name + ext if not name.endswith(ext) else name))
def code_block(m):
    name = m.group(1); f = path(name)
    r = subprocess.run([sys.executable, "-I", str(f)] + ([str(pdf)] if name == "c13_pdf" else []),
                       capture_output=True, text=True, timeout=900, cwd=tmp)
    assert r.returncode == 0, (name, r.stderr[-500:])
    return (f'<div class="code"><pre><code class="py">{html.escape(f.read_text().rstrip())}</code></pre><button class="copy" type="button">Copy</button></div>'
            f'<p class="ran">Output when I ran <code>{name}.py</code>:</p><div class="out">{html.escape(r.stdout.rstrip())}</div>')
def text_block(m):
    t = next(ROOT.joinpath("code").rglob(m.group(1).replace(".txt", "*"))).read_text().rstrip()
    return f'<div class="code"><pre><code>{html.escape(t)}</code></pre><button class="copy" type="button">Copy</button></div>'
src = re.sub(r'@@CODE:(\w+)@@', code_block, src)
src = re.sub(r'@@TEXT:([\w.]+)@@', text_block, src)
spec = importlib.util.spec_from_file_location('muse', B / 'muse.py'); muse = importlib.util.module_from_spec(spec); spec.loader.exec_module(muse)
gal = []
for cid in re.findall(r'<section class="band ch" id="([\w-]+)"', src):
    title, art, story, bridge = muse.MUSES[cid]
    no = re.search(r'id="%s".*?<p class="no">(.*?)</p>' % cid, src, re.S).group(1)
    card = (f'<aside class="muse" aria-label="The muse: {title}"><div>{art}</div><div><p class="k">The muse</p><h4>{title}</h4>'
            f'<p>{story}</p><p class="bridge"><span>The bridge</span>{bridge}</p></div></aside>\n')
    start = src.index(f'id="{cid}"'); end = src.find('<section', start); end = len(src) if end < 0 else end
    c = [i for i in (src.find(k, start, end) for k in ('<h3', '<table', '<div class="flow"')) if i >= 0]
    pos = min(c) if c else src.index('</div></div>\n', src.index('class="cf-lead"', start)) + len('</div></div>\n')
    src = src[:pos] + card + src[pos:]
    gal.append(f'<a href="#{cid}">{art}<span><small>{no}</small><br>{title}</span></a>')
src = src.replace('@@GALLERY@@', ''.join(gal))
assert '@@' not in src
sys.path.insert(0, str(B)); import glossary
src = glossary.apply(src, 'ins').replace('</style>', glossary.CSS + '</style>', 1)
(ROOT / "docs/index.html").write_text(src); print(len(src), "bytes")
