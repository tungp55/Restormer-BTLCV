#!/usr/bin/env python
"""Markdown -> PDF without pandoc/LaTeX: python-markdown (HTML) + headless Chrome (print to PDF).

    python scripts/md_to_pdf.py report/report.md report/report.pdf

Needs the `markdown` package (installed in the conda env `restormer`) and a headless Chrome/Chromium.
Chrome is searched in: $CHROME, ~/.cache/puppeteer/chrome-headless-shell/*/*/chrome-headless-shell, google-chrome, chromium, chromium-browser.
Relative image paths in the markdown (e.g. ../results/figures/x.png) are resolved against the markdown file's folder.
Vietnamese text needs a font with the glyphs: DejaVu Sans is used (present on most Linux installs).
CPU only, light (one browser process).
"""
import argparse
import glob
import html
import os
import shutil
import subprocess
import sys
import tempfile

import markdown

CSS = """
@page { size: A4; margin: 16mm 14mm 16mm 14mm; }
body { font-family: 'DejaVu Sans', 'Liberation Sans', Arial, sans-serif; font-size: 10pt; line-height: 1.45; color: #111; }
h1 { font-size: 19pt; border-bottom: 2px solid #1f3a5f; padding-bottom: 4px; color: #1f3a5f; }
h2 { font-size: 15pt; border-bottom: 1px solid #aab; padding-bottom: 2px; margin-top: 22px; color: #1f3a5f; page-break-after: avoid; }
h3 { font-size: 12pt; margin-top: 16px; color: #1f3a5f; page-break-after: avoid; }
h4 { font-size: 10.5pt; page-break-after: avoid; }
p, li { text-align: left; }
table { border-collapse: collapse; margin: 8px 0 10px 0; font-size: 8.4pt; page-break-inside: auto; width: auto; max-width: 100%; }
tr { page-break-inside: avoid; }
th, td { border: 1px solid #99a; padding: 2px 5px; vertical-align: top; }
th { background: #e8edf5; }
code { font-family: 'DejaVu Sans Mono', monospace; font-size: 8.6pt; background: #f2f2f5; padding: 0 2px; }
pre { background: #f6f6f9; border: 1px solid #ccd; padding: 6px 8px; font-size: 6.6pt; line-height: 1.25; white-space: pre; overflow: hidden; page-break-inside: avoid; }
pre code { background: none; padding: 0; font-size: inherit; }
img { max-width: 100%; height: auto; display: block; margin: 6px auto; }
blockquote { border-left: 3px solid #aab; margin-left: 0; padding-left: 10px; color: #333; }
hr { border: 0; border-top: 1px solid #bbb; margin: 14px 0; }
"""


def find_chrome():
    cands = [os.environ.get('CHROME')]
    cands += sorted(glob.glob(os.path.expanduser('~/.cache/puppeteer/chrome-headless-shell/*/*/chrome-headless-shell')), reverse=True)
    cands += [shutil.which(n) for n in ('google-chrome', 'google-chrome-stable', 'chromium', 'chromium-browser')]
    for c in cands:
        if c and os.path.isfile(c) and os.access(c, os.X_OK):
            return c
    sys.exit('no headless Chrome found (set $CHROME)')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('md')
    ap.add_argument('pdf')
    ap.add_argument('--title', default=None)
    a = ap.parse_args()
    md_path = os.path.abspath(a.md)
    text = open(md_path, encoding='utf-8').read()
    body = markdown.markdown(text, extensions=['tables', 'fenced_code', 'sane_lists', 'attr_list'])
    title = a.title or next((l.lstrip('# ').strip() for l in text.splitlines() if l.startswith('# ')), os.path.basename(md_path))
    base = 'file://' + os.path.dirname(md_path) + '/'
    doc = (f'<!doctype html><html lang="vi"><head><meta charset="utf-8"><base href="{html.escape(base)}">'
           f'<title>{html.escape(title)}</title><style>{CSS}</style></head><body>{body}</body></html>')
    with tempfile.TemporaryDirectory() as tmp:
        hp = os.path.join(tmp, 'doc.html')
        open(hp, 'w', encoding='utf-8').write(doc)
        out = os.path.abspath(a.pdf)
        cmd = [find_chrome(), '--no-sandbox', '--disable-gpu', '--allow-file-access-from-files', '--no-pdf-header-footer',
               f'--print-to-pdf={out}', 'file://' + hp]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        if not os.path.exists(out):
            sys.exit('PDF not created:\n' + r.stderr[-800:])
    print('wrote', out, os.path.getsize(out) // 1024, 'KB')


if __name__ == '__main__':
    main()
