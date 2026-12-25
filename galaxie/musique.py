"""Musique originale synthétisée (aucun échantillon) : ré mineur, 100 bpm, 11 mesures, 26,4 s. python musique.py sortie.wav"""
import sys, numpy as np
from scipy import signal
from scipy.io import wavfile
SR = 48000; B = .6; BAR = 2.4; T = 26.4; N = int(T*SR); R = np.random.default_rng(5); hz = lambda m: 440*2**((m-69)/12)
L = {k: np.zeros((N+SR*8, 2)) for k in ('sec', 'esp', 'bas')}
def pose(k, t, x, g=1., pan=0.):
    i = int(t*SR); x = np.atleast_2d(x.T).T; x = np.repeat(x, 2, 1) if x.shape[1] == 1 else x; n = min(len(x), len(L[k])-i)
    if n > 0 and i >= 0: L[k][i:i+n] += x[:n]*g*np.array([np.cos((pan+1)*np.pi/4), np.sin((pan+1)*np.pi/4)])*1.414
def t_(d): return np.arange(int(d*SR))/SR
def bp(x, a, b, o=2): return signal.sosfilt(signal.butter(o, [a, b], 'band', fs=SR, output='sos'), x, axis=0)
def lp(x, f, o=2): return signal.sosfilt(signal.butter(o, f, 'low', fs=SR, output='sos'), x, axis=0)
def hp(x, f, o=2): return signal.sosfilt(signal.butter(o, f, 'high', fs=SR, output='sos'), x, axis=0)
def env(n, a, r): e = np.ones(n); i, j = int(a*SR), int(r*SR); e[:i] = np.sin(np.linspace(0, np.pi/2, i))**2; e[-j:] *= np.cos(np.linspace(0, np.pi/2, j))**2; return e
def nappe(notes, d, br0, br1, a=.7, r=1.4, voix=6):          # nappe stéréo additive désaccordée, brillance évolutive
    t = t_(d); o = np.zeros((len(t), 2)); br = np.linspace(br0, br1, len(t))
    for m in notes:
        for v in range(voix):
            f = hz(m)*2**(R.normal(0, 5.5)/1200); p = R.random()*6.28; vib = 1+.0016*np.sin(2*np.pi*R.uniform(.12, .35)*t+p); ph = 2*np.pi*np.cumsum(f*vib)/SR+p; w = np.zeros(len(t))
            for h in range(1, 13):
                if f*h < 9000: w += np.sin(ph*h+R.random()*6)/h**1.05*np.exp(-f*h/br)
            q = R.uniform(-.9, .9); o += w[:, None]*np.array([np.sqrt((1-q)/2), np.sqrt((1+q)/2)])
    return o*env(len(t), a, r)[:, None]/len(notes)/voix**.5
def cloche(m, d=3.5, k=1.):
    t = t_(d); f = hz(m); return sum(a*np.sin(2*np.pi*f*r*t+R.random())*np.exp(-t*q) for r, a, q in ((1, 1, 1.5), (2.003, .45, 2.4), (3.01, .22*k, 4), (4.2, .12*k, 6), (5.43, .07*k, 9)))*np.minimum(t/.003, 1)
def pince(m, br=2500, d=.5):
    t = t_(d); f = hz(m); return sum(np.sin(2*np.pi*f*h*t)/h*np.exp(-f*h/br)*np.exp(-t*(5+h*2.2)) for h in range(1, 12))*np.minimum(t/.002, 1)
def coup(f0=46, f1=120, d=.6, dur=6.): t = t_(d); return np.sin(2*np.pi*np.cumsum(f0+(f1-f0)*np.exp(-t*38))/SR)*np.exp(-t*dur)*np.minimum(t/.002, 1)*np.minimum((d-t)/.02, 1)
def impact(d=4.):
    t = t_(d); x = np.sin(2*np.pi*np.cumsum(32+60*np.exp(-t*9))/SR)*np.exp(-t*1.3); n = R.standard_normal((len(t), 2)); return np.tanh(x*1.8)[:, None]*.9+lp(n, 900)*np.exp(-t*3.2)[:, None]*.9+hp(n, 3500)*np.exp(-t*5)[:, None]*.12
def montee(d, lo=300, hi=7000):       # souffle dont le filtre s'ouvre, fait par bandes fondues
    t = t_(d); u = t/d; n = R.standard_normal((len(t), 2)); o = np.zeros_like(n)
    for i, f in enumerate(np.geomspace(lo, hi, 9)): o += bp(n, f*.75, f*1.33)*np.exp(-((u*8-i)/1.3)**2)[:, None]
    f = 110*2**(u**1.6*2); s = np.sin(2*np.pi*np.cumsum(f)/SR)*.18+np.sin(2*np.pi*np.cumsum(f*1.5)/SR)*.10; return (o*1.4+s[:, None])*(u**2.1)[:, None]*np.minimum((d-t)/.03, 1)[:, None]
def braam(m, d=3.2):
    t = t_(d); e = np.minimum(t/.05, 1)*np.exp(-t*.95); o = 0
    for q in (-9, 0, 8, 3): f = hz(m)*2**(q/1200); o = o+sum(np.sin(2*np.pi*f*h*t+R.random()*6)/h**.75*np.exp(-f*h/(600+3600*np.exp(-t*1.5))) for h in range(1, 26))
    return np.tanh(o*.5)*e
# --- 1. le noir (mesures 1-2)
pose('bas', 0, np.sin(2*np.pi*hz(26)*t_(5.4))*env(int(5.4*SR), 1.2, .8), .20); pose('esp', 0, nappe([38, 45, 57], 5.6, 260, 900, 1.2, .8), .55)
for k in range(4):
    for d, g in ((0, 1.), (.24, .55)): pose('bas', k*1.2+d, coup(42, 78, .5, 9), .50*g*(.55+.15*k))
for t, m, g in ((.6, 81, .5), (1.8, 88, .4), (2.4, 86, .45), (3., 93, .35), (3.6, 89, .5), (4.2, 88, .4)): pose('esp', t, cloche(m), .17*g, R.uniform(-.6, .6))
pose('esp', 2.4, montee(2.4), .16)
# --- 2. l'étoile (3-4,5), 3. la galaxie (5-7), plongée (8)
pose('sec', 4.8, impact(), .42); pose('esp', 4.8, impact(3), .16)
AC = [(38, [50, 57, 62, 65, 69]), (34, [50, 58, 62, 65, 70]), (41, [48, 57, 60, 65, 72]), (36, [48, 55, 64, 67, 74]), (38, [50, 57, 65, 69, 77]), (34, [50, 58, 65, 70, 77])]
for i, (b, ac) in enumerate(AC):
    t0 = 4.8+i*BAR; f = i/5; pose('esp', t0-.15, nappe(ac, BAR+1.1, 700+900*f, 1000+2600*f, .35, 1.), .60+.25*f)
    x = np.sin(2*np.pi*hz(b)*t_(BAR+.05))+.35*np.sin(4*np.pi*hz(b)*t_(BAR+.05)); pose('bas', t0, x*env(len(x), .05, .15), .22+.05*f)
    n16 = 8 if i < 2 else 16
    for k in range(n16):
        m = (ac+[ac[1]+12, ac[3]+12, ac[2]+12])[[0, 2, 4, 5, 3, 6, 4, 7, 1, 3, 5, 6, 2, 4, 7, 5][k*(16//n16) % 16]]+12; pose('esp' if k % 3 == 0 else 'sec', t0+k*BAR/n16, pince(m, 900+3200*f), (.10+.045*f)*(1.2 if k % 4 == 0 else .8), .75*np.sin(k*1.9+i))
    if i >= 1 and i < 5:
        for k in range(4): pose('bas', t0+k*B, coup(48, 130, .4, 8), .34+.05*i)
    if i >= 2 and i < 5:
        for k in range(8): n = R.standard_normal(int(.07*SR)); pose('sec', t0+k*B/2+B/4, hp(n, 7000)*np.exp(-t_(.07)[:len(n)]*60), .035, .3*(-1)**k)
for t, m in ((9.6, 81), (10.8, 84), (12., 86), (13.2, 89), (14.4, 88), (15.6, 84), (16.8, 86)): pose('esp', t, cloche(m, 4, .6), .15, R.uniform(-.4, .4))
pose('esp', 9.6, montee(2.4, 300, 4000), .10); pose('sec', 12., impact(3), .20)
pose('esp', 14.4, montee(4.62), .30); pose('sec', 16.8, montee(2.25, 500, 9000), .22)
for k in range(24):
    t = 16.8+2.25*(1-(1-k/24)**1.6); n = R.standard_normal(int(.12*SR)); pose('esp', t, bp(n, 180, 2600)*np.exp(-t_(.12)[:len(n)]*34), .04+.10*(k/24)**2)
# --- 4. le trou noir (9-11)
G = 19.2; pose('sec', G, impact(5), .72); pose('esp', G, impact(4), .30)
for i, (b, ac) in enumerate([(26, [38, 45, 50, 53, 57, 62]), (22, [34, 46, 50, 53, 58, 62]), (26, [38, 45, 50, 57, 62, 65])]):
    t0 = G+i*BAR; dd = BAR+.8 if i < 2 else 1.9; pose('sec', t0, braam(b+12, 2.6), .30 if i < 2 else .20); pose('esp', t0, braam(b+24, 2.4), .13); pose('esp', t0, nappe(ac+[ac[-1]+12], dd, 5200, 3000, .05, .7), .85)
    for k in range(8 if i < 2 else 4):
        x = np.tanh(2.2*np.sin(2*np.pi*hz(b+12)*t_(.27)))*env(int(.27*SR), .006, .08); pose('bas', t0+k*B/2, x, .24)
    for k in range(4 if i < 2 else 2): pose('bas', t0+k*B, coup(44, 170, .5, 6.5), .72)
    for k in ((1, 3) if i < 2 else (1,)): n = R.standard_normal((int(.45*SR), 2)); pose('esp', t0+k*B, bp(n, 250, 5000)*np.exp(-t_(.45)*11)[:len(n), None], .16)
    for k in range(16 if i < 2 else 8): m = [62, 69, 74, 77, 81, 77, 74, 69][k % 8]+(0 if i != 1 else [0, 1, 0, 0, 1, 0, 0, 1][k % 8]); pose('sec' if k % 2 else 'esp', t0+k*B/4, pince(m, 9000, .4), .22, .8*np.sin(k*2.4))
x = montee(1.4, 6000, 200); pose('esp', 24.6, x, .20); pose('esp', 25.55, cloche(86, 4), .20); pose('esp', 25.55, cloche(81, 4), .08, .4)
for k in range(16):       # souffle rythmé, donne de l'air au troisième acte
    n = R.standard_normal((int(.09*SR), 2)); pose('esp', G+k*B/2+B/4, hp(n, 6000)*np.exp(-t_(.09)*45)[:len(n), None], .07, .35*(-1)**k)
# --- mixage : réverbération longue, compression au rythme de la grosse caisse, limiteur doux
n = int(3.6*SR); t = np.arange(n)/SR; ir = R.standard_normal((n, 2))*np.exp(-t*1.9)[:, None]; ir = hp(lp(ir, 5200, 1), 180); ir[:int(.018*SR)] = 0; ir /= np.sqrt((ir**2).sum(0))
rv = np.stack([signal.fftconvolve(L['esp'][:, c]+.12*L['sec'][:, c], ir[:, c])[:len(L['esp'])] for c in (0, 1)], 1)
du = np.ones(len(rv))
for a in [4.8+BAR+k*B for k in range(16)]+[G+k*B for k in range(10)]: i = int(a*SR); q = np.arange(int(.42*SR))/SR; du[i:i+len(q)] = np.minimum(du[i:i+len(q)], 1-.45*np.exp(-q*8))
o = (L['esp']*.75+rv*.62+L['sec'])*du[:, None]+L['bas']; o = hp(o, 26)[:N]; o = o+1.0*hp(o, 1500, 1)+.8*hp(o, 6000, 1); q = np.arange(N)/SR; o *= (1-.0*q)[:, None]
o[int(19.06*SR):int(19.2*SR)] *= np.linspace(1, .05, int(19.2*SR)-int(19.06*SR))[:, None]**.7
o *= np.minimum(1, (T-q)/.5)[:, None]; o = np.tanh(o/np.percentile(np.abs(o), 99.7)*.95); o *= .89/np.abs(o).max(); wavfile.write(sys.argv[1], SR, (o*32767).astype(np.int16))
for a, b in ((0, 4.8), (4.8, 9.6), (9.6, 16.8), (16.8, 19.05), (19.2, 24), (25.6, 26.4)): print(a, b, 'dB', round(20*np.log10(np.sqrt((o[int(a*SR):int(b*SR)]**2).mean())), 1))
