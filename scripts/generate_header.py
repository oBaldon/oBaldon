#!/usr/bin/env python3
"""Generate the profile headers using only Python's standard library.

Run from the repository root: python3 scripts/generate_header.py
The figure is an orthographic projection of a torus, sampled at fixed
poloidal and toroidal angles; it is a geometric study, not a data plot.
"""
from math import cos, sin, pi
from pathlib import Path
from xml.sax.saxutils import escape

WIDTH, HEIGHT = 1200, 320
PALETTES = {
    'light': {'bg': '#f3f5f5', 'ink': '#17272f', 'muted': '#455b65', 'line': '#758d96', 'rule': '#c4d0d1', 'accent': '#385d69'},
    'dark': {'bg': '#17232a', 'ink': '#eef3f2', 'muted': '#bdcbcb', 'line': '#78969d', 'rule': '#435960', 'accent': '#a6c8c9'},
}


def project(u, v):
    # Torus of major radius 1 and minor radius 0.46, viewed at an incline.
    radius = 1 + .46 * cos(v)
    x = radius * cos(u)
    y = .48 * radius * sin(u) - .70 * .46 * sin(v)
    return 930 + 163 * x, 160 + 125 * y


def path(points):
    return ' '.join(('M' if i == 0 else 'L') + f'{x:.1f},{y:.1f}' for i, (x, y) in enumerate(points)) + ' Z'


def make_svg(c):
    curves = []
    for j in range(12):
        v = 2 * pi * j / 12
        curves.append(path([project(2 * pi * i / 160, v) for i in range(160)]))
    for j in range(20):
        u = 2 * pi * j / 20
        curves.append(path([project(u, 2 * pi * i / 80) for i in range(80)]))
    lines = '\n'.join(f'    <path d="{d}"/>' for d in curves)
    label = escape('Computer Scientist | AI & Software Engineer')
    return f'''<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="320" viewBox="0 0 1200 320" role="img" aria-labelledby="title desc">
  <title id="title">Douglas Baldon — {label}</title>
  <desc id="desc">A typographic header beside a geometric study of a torus.</desc>
  <rect width="1200" height="320" fill="{c['bg']}"/>
  <path d="M48 39H1152 M48 281H1152" fill="none" stroke="{c['rule']}" stroke-width="1"/>
  <path d="M48 39H104" stroke="{c['accent']}" stroke-width="3"/>
  <g font-family="Georgia, 'Times New Roman', serif" fill="{c['ink']}">
    <text x="48" y="151" font-size="62" letter-spacing="-1.5">Douglas Baldon</text>
  </g>
  <text x="51" y="195" font-family="Arial, Helvetica, sans-serif" font-size="24" fill="{c['muted']}">{label}</text>
  <g fill="none" stroke="{c['line']}" stroke-width="1" opacity=".62" stroke-linejoin="round">
{lines}
  </g>
</svg>
'''


if __name__ == '__main__':
    for name, colors in PALETTES.items():
        Path(f'assets/header-{name}.svg').write_text(make_svg(colors), encoding='utf-8')
