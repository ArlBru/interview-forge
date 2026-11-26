"""Regenerate docs/index.html from the templates, the muses and the code (re-running every script).
Usage: python build/build.py      (from the repository root)"""
import html, importlib.util, json, pathlib, re, subprocess, sys, tempfile
ROOT = pathlib.Path(__file__).resolve().parents[1]; B = ROOT / "build"
TPL = ["t0_head.html", "t1_part1.html", "t2_part2.html", "t3_part2b.html", "t4_part3.html", "t5_script.html"]
src = "".join((B / "templates" / t).read_text() for t in TPL)
code_map = json.loads((B / "code_map.json").read_text())
tmp = pathlib.Path(tempfile.mkdtemp()); pdf = tmp / "bordereaux.pdf"
subprocess.run([sys.executable, str(ROOT / "code/_sample/make_pdf.py"), str(pdf)], check=True)

def run(path):
    args = [sys.executable, str(ROOT / path)] + ([str(pdf)] if path.endswith("c13_pdf.py") else [])
    r = subprocess.run(args, capture_output=True, text=True, timeout=900, cwd=tmp)
    if r.returncode: sys.exit(f"{path} failed:\n{r.stderr[-1500:]}")
    return r.stdout.rstrip()

def code_block(m):
    name = m.group(1); path = code_map[name]; code = (ROOT / path).read_text().rstrip()
    return (f'<div class="code"><pre><code class="py">{html.escape(code)}</code></pre><button class="copy" type="button">Copy</button></div>'
            f'<p class="ran">Output when I ran <code>{name}.py</code>:</p><div class="out">{html.escape(run(path))}</div>')
def text_block(m):
    t = (ROOT / code_map[m.group(1)]).read_text().rstrip()
    return f'<div class="code"><pre><code>{html.escape(t)}</code></pre><button class="copy" type="button">Copy</button></div>'
src = re.sub(r"@@CODE:(\w+)@@", code_block, src); src = re.sub(r"@@TEXT:([\w.]+)@@", text_block, src)

spec = importlib.util.spec_from_file_location("muse", B / "muse.py"); muse = importlib.util.module_from_spec(spec); spec.loader.exec_module(muse)
gal = []
for cid in re.findall(r'<section class="band ch" id="([\w-]+)"', src):
    title, art, story, bridge = muse.MUSES[cid]
    no = re.search(r'id="%s".*?<p class="no">(.*?)</p>' % cid, src, re.S).group(1)
    card = (f'<aside class="muse" aria-label="The muse: {title}"><div>{art}</div><div><p class="k">The muse</p><h4>{title}</h4>'
            f'<p>{story}</p><p class="bridge"><span>The bridge</span>{bridge}</p></div></aside>\n')
    start = src.index(f'id="{cid}"'); pos = min(i for i in (src.find(k, start) for k in ("<h3", "<table", '<div class="flow"')) if i >= 0)
    src = src[:pos] + card + src[pos:]
    gal.append(f'<a href="#{cid}">{art}<span><small>{no}</small><br>{title}</span></a>')
src = src.replace("@@GALLERY@@", "".join(gal))
assert "@@" not in src
(ROOT / "docs/index.html").write_text(src); print("wrote docs/index.html", len(src), "bytes")
