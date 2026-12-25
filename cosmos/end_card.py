"""Écran final TikTok (images 558-677), dessiné en vectoriel. Pseudo modifiable : python end_card.py @pseudo"""
import sys, os, base64, json, subprocess, numpy as np
OUT = os.environ['COSMOS_OUT']+'/1080/END'; os.makedirs(OUT, exist_ok=True); H = (sys.argv[1] if len(sys.argv) > 1 else '@sanjariuss').lstrip('@')
F = base64.b64encode(open(os.path.dirname(os.path.realpath(__file__))+'/lib/figtree-latin-400-normal.woff2', 'rb').read()).decode()
NOTE = "M12.525.02c1.31-.02 2.61-.01 3.91-.02.08 1.53.63 3.09 1.75 4.17 1.12 1.11 2.7 1.62 4.24 1.79v4.03c-1.44-.05-2.89-.35-4.2-.97-.57-.26-1.1-.59-1.62-.93-.01 2.92.01 5.84-.02 8.75-.08 1.4-.54 2.79-1.35 3.94-1.31 1.92-3.58 3.17-5.91 3.21-1.43.08-2.86-.31-4.08-1.03-2.02-1.19-3.44-3.37-3.65-5.71-.02-.5-.03-1-.01-1.49.18-1.9 1.12-3.72 2.58-4.96 1.66-1.44 3.98-2.13 6.15-1.72.02 1.48-.04 2.96-.04 4.44-.99-.32-2.15-.23-3.02.37-.63.41-1.11 1.04-1.36 1.75-.21.51-.15 1.07-.14 1.61.24 1.64 1.82 3.02 3.5 2.87 1.12-.01 2.19-.66 2.77-1.61.19-.33.4-.67.41-1.06.1-1.79.06-3.57.07-5.36.01-4.03-.01-8.05.02-12.07z"
CY, RD, BG = '#00dff4', '#ff1f50', '#0d0d18'
T = lambda x: f'M{x},428h80l-8,27h-22v81h-26v-81h-24z'
K = lambda x: f'M{x},428h25v62l26,-29h31l-33,35l36,40h-32l-28,-33v33h-25z'
WORD = f'<g transform="translate(88 310) scale(.33333)" fill="#fff"><path d="{T(360)}"/><circle cx="457" cy="441" r="13.5"/><rect x="445" y="461" width="25" height="75"/><path d="{K(481)}"/><path d="{T(572)}"/>' + ''.join(f'<circle cx="{694+d}" cy="490" r="34" fill="none" stroke="{c}" stroke-width="23"/>' for d, c in ((-6, CY), (6, RD), (0, '#fff'))) + f'<path d="{K(752)}"/></g>'
def note(x, y, s, main, dx, dy, sx=1.):
    g = lambda ox, oy, c, st='': f'<path d="{NOTE}" transform="translate({x+ox} {y+oy}) scale({s*sx} {s}) translate(-12 -12)" fill="{c}" {st}/>'
    return g(-dx, dy, CY)+g(dx, -dy, RD)+g(0, 0, main)
JIT = [(3.2, -2.2), (3.4, -2.), (3.4, -1.8), (3.6, 1.2), (3.8, 1.4), (2., .8), (2., -.8), (2., .8), (2.6, 1.6), (3.4, 1.4), (4, 1.6), (3.6, 1.2), (3.6, -1.2), (3.6, -1.6), (3.4, -1.8), (3.4, -1.8), (3.4, 1.2), (3.4, 1.4), (3.4, 1.4), (3.4, 1.2), (2.4, 1.), (2.2, .8), (2.6, 1.), (2.8, 1.), (3.2, 1.2), (3.8, 1.8)]
def jit(f): i = f if f < len(JIT) else len(JIT)-10+(f-len(JIT)) % 10; return JIT[i]
rr = lambda x0, y0, x1, y1, r, c, e='': f'<rect x="{x0}" y="{y0}" width="{x1-x0}" height="{y1-y0}" rx="{r}" fill="{c}" {e}/>'
B = 'filter="url(#b)"'
def bar(red, cy, wh, dk, blur=False):
    e = B if blur else ''; return rr(*red, 6, RD, e)+rr(*cy, 6, CY, e)+rr(*wh, 5, '#fff')+rr(*dk, 4, BG)
def bars(f):
    k = f+558
    if k < 562: return ''
    if k == 562: return '<rect x="10" y="560" width="554" height="50" fill="url(#g1)"/>'
    if k < 566: return '<rect x="5" y="560" width="566" height="50" fill="url(#g2)"/><path d="M190 560h160q3 0 3 5v40q0 5 -3 5h-160z" fill="url(#g3)"/>'
    if k == 566: return bar((110, 559, 458, 609), (116, 561, 464, 611), (112, 560, 461, 610), (130, 566, 408, 606))
    if k <= 568: return bar((90, 548, 450, 602), (122, 560, 484, 614), (122, 560, 450, 602), (130, 567, 416, 598), True)
    if k == 569: return bar((72, 533, 448, 598), (122, 562, 499, 630), (122, 562, 448, 598), (130, 570, 436, 588), True)
    if k <= 572: return bar((73, 530, 454, 596), (113, 567, 499, 635), (113, 567, 454, 596), (127, 574, 448, 586))
    if k <= 574: return bar((98, 541, 466, 602), (108, 561, 480, 622), (108, 561, 466, 602), (131, 572, 443, 588), True)
    if k == 575: return bar((126, 561, 475, 611), (105, 558, 453, 608), (126, 560, 455, 609), (141, 572, 441, 594))
    if k <= 578: return bar((126, 561, 475, 611), (105, 558, 453, 608), (126, 560, 455, 609), (153, 570, 441, 600))
    u = np.interp(k, [579, 580, 582, 584, 588], [162, 166, 152, 134, 126]); v = np.interp(k, [579, 581, 582, 584, 588], [440, 440, 424, 410, 401]); s = bar((120, 560, 466, 611), (110, 560, 455, 611), (114.7, 560, 460.7, 611), (u, 565, v, 605))
    if k >= 580: s += note(430, 585.5, 1.38, '#0d0d18', 1.2, .5, np.interp(k, [580, 582, 584], [.3, .55, 1.]))
    if k >= 582: x = np.interp(k, [582, 584, 588], [147, 148, 149.5]); s += f'<g clip-path="inset(0)" fill="none" stroke="#e9e9ef" stroke-width="2"><circle cx="{x}" cy="583" r="10.5"/><path d="M{x+7.6} 590.6l6.5 6" stroke-linecap="round" stroke-width="2.6"/></g>'
    if k >= 585: a = np.interp(k, [585, 588], [.25, 1]); s += f'<text x="{88+393/3}" y="{310+847/3}" font-family="F" font-size="22.3" fill="#dcdce4" opacity="{a}"><tspan stroke="#fff" stroke-width=".5">@</tspan><tspan dx="6.5">{H}</tspan></text>'
    return s
DEF = f'<defs><filter id="b" x="-10%" y="-30%" width="120%" height="160%"><feGaussianBlur stdDeviation="2.6 1.6"/></filter><linearGradient id="g1"><stop offset=".40" stop-color="{CY}"/><stop offset=".485" stop-color="{BG}"/><stop offset=".53" stop-color="{RD}"/></linearGradient><linearGradient id="g2"><stop offset="0" stop-color="{BG}"/><stop offset=".09" stop-color="{CY}"/><stop offset=".60" stop-color="{CY}"/><stop offset=".69" stop-color="{RD}"/><stop offset=".90" stop-color="{RD}"/><stop offset="1" stop-color="{BG}"/></linearGradient><linearGradient id="g3"><stop offset="0" stop-color="{CY}"/><stop offset=".2" stop-color="#fff"/></linearGradient></defs>'
S = []
for f in range(120):
    dx, dy = jit(f); S.append(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 576 1024" width="1080" height="1920">{DEF}<rect width="576" height="1024" fill="{BG}"/>{note(284.3, 388.5, 4.0, "#fff", dx, dy)}{WORD}{bars(f)}</svg>')
json.dump(S, open(OUT+'/svg.json', 'w'))
open(OUT+'/r.cjs', 'w').write("const{chromium}=require('playwright');(async()=>{const s=JSON.parse(require('fs').readFileSync('%s/svg.json'));const b=await chromium.launch();const p=await b.newPage({viewport:{width:1080,height:1920}});await p.setContent(`<style>@font-face{font-family:F;src:url(data:font/woff2;base64,%s)}body{margin:0}</style><div id=d></div><p style='font-family:F'>a</p>`);await p.evaluate(()=>document.fonts.load('20px F'));let l='',li=0;for(let i=0;i<s.length;i++){await p.evaluate(x=>{document.getElementById('d').innerHTML=x},s[i]);await p.screenshot({path:'%s/'+String(i).padStart(3,'0')+'.png'})}await b.close()})()" % (OUT, F, OUT))
subprocess.run(['node', OUT+'/r.cjs'], check=True)
