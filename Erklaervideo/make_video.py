# -*- coding: utf-8 -*-
"""2D-Erklaerfilm: Freihandel im EU-Binnenmarkt (Pillow + espeak-ng/mbrola + ffmpeg)."""
import os, sys, math, re, subprocess, wave
import numpy as np
from multiprocessing import Pool
from PIL import Image, ImageDraw, ImageFont

W, H, FPS = 1920, 1080, 24
HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.join(HERE, "build")
os.makedirs(WORK, exist_ok=True)
VOICE = "mb-de6"
_fonts = {}
def F(s, b=False):
    k = (s, b)
    if k not in _fonts:
        _fonts[k] = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans%s.ttf" % ("-Bold" if b else ""), s)
    return _fonts[k]

YEARS = list(range(1993, 2021))
# Werte aus den teacheconomy-Diagrammen abgelesen (Naeherungswerte)
D = {
 "alq": {
  "Deutschland": [7.7,8.7,8.1,8.8,9.9,9.8,8.9,7.9,7.8,8.5,9.8,10.7,11.2,10.2,8.7,7.5,7.7,6.9,5.8,5.4,5.2,5.0,4.6,4.2,3.8,3.0,3.0,3.9],
  "Frankreich":  [11.3,12.6,12.0,12.9,13.1,12.6,12.5,10.8,9.2,9.2,8.9,9.3,8.9,8.9,8.0,7.4,9.1,9.3,9.2,9.8,10.3,10.3,10.4,10.0,9.0,9.0,8.0,8.0],
  "Italien":     [10.2,11.1,11.7,11.9,12.0,12.2,11.7,10.6,9.5,9.0,8.9,7.9,7.7,6.8,6.1,6.7,7.8,8.4,8.4,10.7,12.2,12.7,11.9,11.7,11.2,11.0,10.0,9.2],
  "Spanien":     [22.1,24.2,22.7,22.1,20.6,18.6,15.5,13.8,10.5,11.2,11.3,11.1,9.2,8.5,8.2,11.3,17.9,19.9,21.4,24.8,26.1,24.4,22.1,19.6,17.0,15.3,14.0,15.6],
  "Griechenland":[8.6,8.9,9.1,9.7,9.6,10.9,11.9,11.2,10.4,10.0,9.4,10.3,10.0,9.0,8.4,7.8,9.6,12.7,17.9,24.5,27.5,26.5,24.9,23.9,21.0,19.0,17.0,16.0],
  "Rumänien":    [8.0,8.2,8.0,6.7,5.5,5.6,6.2,7.0,6.6,8.1,7.0,7.7,7.2,7.3,6.4,5.8,6.9,7.0,7.2,6.8,7.1,6.8,6.8,6.4,4.9,4.0,4.0,5.0],
  "Polen":       [14.0,14.4,13.3,12.3,10.9,10.2,12.3,16.1,18.3,20.0,19.4,19.1,17.8,13.9,9.6,7.1,8.2,9.7,9.7,10.1,10.3,9.0,7.5,6.2,4.9,3.9,3.3,3.2],
  "Portugal":    [5.2,6.7,7.1,7.3,6.6,4.6,4.5,3.8,3.8,4.5,6.1,6.3,7.6,7.7,8.0,7.6,9.4,10.8,12.7,15.5,16.2,13.9,12.4,11.1,8.9,7.0,6.5,7.0],
 },
 "bip": {
  "Deutschland": [2.07,2.21,2.59,2.50,2.22,2.24,2.20,1.95,1.95,2.08,2.50,2.82,2.86,3.00,3.43,3.75,3.41,3.40,3.75,3.54,3.75,3.87,3.36,3.47,3.66,3.95,3.86,3.81],
  "Frankreich":  [1.33,1.39,1.60,1.61,1.46,1.50,1.49,1.36,1.38,1.49,1.84,2.12,2.20,2.32,2.66,2.92,2.69,2.64,2.86,2.68,2.81,2.85,2.44,2.47,2.59,2.79,2.72,2.60],
  "Italien":     [1.07,1.10,1.17,1.31,1.24,1.27,1.25,1.14,1.16,1.27,1.57,1.80,1.85,1.94,2.20,2.39,2.19,2.13,2.29,2.09,2.14,2.16,1.84,1.88,1.96,2.09,2.01,1.89],
  "Spanien":     [0.52,0.53,0.61,0.64,0.59,0.62,0.63,0.60,0.62,0.70,0.91,1.07,1.15,1.26,1.48,1.63,1.50,1.43,1.48,1.34,1.36,1.38,1.20,1.23,1.31,1.42,1.39,1.28],
  "Griechenland":[0.11,0.12,0.14,0.15,0.15,0.15,0.15,0.13,0.14,0.16,0.20,0.24,0.25,0.27,0.31,0.36,0.33,0.30,0.29,0.25,0.24,0.24,0.20,0.19,0.20,0.21,0.21,0.19],
  "Rumänien":    [0.03,0.03,0.04,0.04,0.04,0.04,0.04,0.04,0.04,0.05,0.06,0.08,0.10,0.12,0.17,0.21,0.17,0.17,0.18,0.17,0.19,0.20,0.18,0.19,0.21,0.24,0.25,0.25],
  "Polen":       [0.09,0.11,0.14,0.16,0.16,0.17,0.17,0.17,0.19,0.20,0.22,0.25,0.30,0.34,0.43,0.53,0.44,0.48,0.52,0.50,0.52,0.54,0.48,0.47,0.53,0.59,0.60,0.60],
  "Portugal":    [0.10,0.10,0.12,0.12,0.12,0.13,0.13,0.12,0.12,0.13,0.16,0.19,0.20,0.21,0.24,0.26,0.24,0.24,0.24,0.22,0.23,0.23,0.20,0.21,0.22,0.24,0.24,0.23],
 },
}
COL = {"Deutschland": (25,25,25), "Frankreich": (122,184,40), "Italien": (240,200,0),
       "Spanien": (85,40,130), "Griechenland": (30,60,110), "Rumänien": (240,150,0),
       "Polen": (235,180,20), "Portugal": (150,100,10)}
STATS = {1: ["Deutschland","Frankreich","Italien"], 2: ["Spanien","Griechenland","Rumänien"], 3: ["Deutschland","Portugal","Polen"]}
SCALE = {("alq",1):(30,5),("alq",2):(30,5),("alq",3):(30,5),("bip",1):(4,0.5),("bip",2):(1.8,0.2),("bip",3):(4,0.5)}

THESEN = {
 1: "Zwischen 2015 und 2020 lag die Arbeitslosenquote in Frankreich höher als in Deutschland und niedriger als in Italien.",
 2: "Wenn das deutsche BIP stieg, stieg im selben Jahr meistens auch das französische BIP.",
 3: "Von 2009 bis 2013 stieg die Arbeitslosenquote in Spanien und Griechenland stark an und erreichte in beiden Ländern 2013 ihren Höchststand.",
 4: "Sowohl in Spanien als auch in Griechenland war das BIP 2015 niedriger als 2008.",
 5: "Im Jahr 2012 hatte Portugal mit rund 15 % eine höhere Arbeitslosenquote als Polen mit rund 10 % und Deutschland mit rund 5 %.",
 6: "Polen und Portugal hatten 1993 ein ähnlich hohes BIP. Bis 2020 war das polnische BIP auf etwa das Zweieinhalbfache des portugiesischen gestiegen.",
}

# ---------------- Drehbuch: (Szene, Untertitel) ----------------
SEGS = [
 ("intro", "Hallo! Heute geht es um den EU-Binnenmarkt und den Freihandel in Europa."),
 ("intro", "Seit 1993 ist der Binnenmarkt vollendet. Waren, Dienstleistungen, Kapital und Menschen bewegen sich frei zwischen den Mitgliedstaaten. An den Grenzen fallen keine Zölle mehr an."),
 ("method", "Aber hat jedes Land gleich profitiert? Wir vergleichen die Wirtschaft mit zwei Indikatoren: dem Bruttoinlandsprodukt, kurz BIP, und der Arbeitslosenquote."),
 ("method", "Das BIP ist der Wert aller Waren und Dienstleistungen, die ein Land in einem Jahr herstellt. Die Arbeitslosenquote zeigt, wie viel Prozent der Erwerbspersonen keine Arbeit haben."),
 ("s1a", "Statistik eins: die drei Kernländer Deutschland, Frankreich und Italien. Zuerst die Arbeitslosenquote."),
 ("s1a", "Deutschland hatte um 2005 noch über elf Prozent Arbeitslose. Danach sinkt die Quote fast durchgehend auf unter vier Prozent."),
 ("s1a", "These 1 gehört zu diesem Diagramm. Zwischen 2015 und 2020 lag die Arbeitslosenquote in Frankreich höher als in Deutschland und niedriger als in Italien. Das stimmt: Die grüne Linie liegt immer zwischen der schwarzen und der gelben."),
 ("s1b", "Jetzt das BIP. Deutschland hat mit fast vier Billionen US-Dollar die größte Wirtschaft, danach folgen Frankreich und Italien."),
 ("s1b", "These 2 gehört zum BIP-Diagramm. Wenn das deutsche BIP stieg, stieg im selben Jahr meistens auch das französische. Die Kurven verlaufen fast parallel, zum Beispiel beim Einbruch 2009 und beim Anstieg 2011."),
 ("s2a", "Statistik zwei: Spanien, Griechenland und Rumänien."),
 ("s2a", "These 3 gehört zur Arbeitslosenquote. Von 2009 bis 2013 stieg die Arbeitslosenquote in Spanien und Griechenland stark an und erreichte 2013 ihren Höchststand. In Griechenland über 27 Prozent, in Spanien rund 26 Prozent. Grund war die Finanz- und Eurokrise."),
 ("s2a", "Rumänien blieb dagegen fast immer zwischen vier und acht Prozent."),
 ("s2b", "These 4 gehört zum BIP-Diagramm. Sowohl in Spanien als auch in Griechenland war das BIP 2015 niedriger als 2008. Spanien fiel von etwa 1,6 auf 1,2 Billionen US-Dollar."),
 ("s2b", "Rumänien wächst dagegen langsam, aber stetig und überholt am Ende sogar Griechenland."),
 ("s3a", "Statistik drei: Deutschland, Portugal und Polen."),
 ("s3a", "These 5 gehört zur Arbeitslosenquote. Im Jahr 2012 hatte Portugal mit rund 15 Prozent eine höhere Arbeitslosenquote als Polen mit rund 10 Prozent und Deutschland mit rund 5 Prozent."),
 ("s3a", "Auffällig: Polen hatte um 2002 rund 20 Prozent Arbeitslose. Nach dem EU-Beitritt 2004 sinkt die Quote deutlich."),
 ("s3b", "These 6 gehört zum BIP-Diagramm. Polen und Portugal hatten 1993 ein ähnlich hohes BIP. Bis 2020 war das polnische BIP auf etwa das Zweieinhalbfache des portugiesischen gestiegen."),
 ("s3b", "Deutschland liegt mit großem Abstand vorne. Daneben sehen die Linien von Polen und Portugal fast flach aus."),
 ("zf", "Zwischenfazit: Der Binnenmarkt wirkt nicht überall gleich. Kernländer wie Deutschland sind stabil. Südeuropa wurde von der Krise hart getroffen. Und Länder wie Polen holen kräftig auf."),
 ("p2", "Teil zwei: Freihandel. Er bietet Chancen, hat aber auch Grenzen. Schauen wir uns vier Perspektiven an."),
 ("k", "Käuferinnen und Käufer: Wer in Düsseldorf Schuhe kauft, kann auch Modelle aus Portugal wählen. Mehr Wettbewerb kann die Preise senken."),
 ("k", "Aber: Verschwinden kleine Schuhläden, weil sie preislich kaum mithalten können, gibt es vor Ort weniger Auswahl und Beratung."),
 ("u", "Unternehmen: Eine portugiesische Schuhfabrik kann in mehreren EU-Ländern Kunden gewinnen. Produziert sie mehr Paare, sinken die Kosten pro Paar."),
 ("u", "Aber der größere Markt bringt auch neue Konkurrenten. Wer bei Preis oder Qualität zurückfällt, kann Aufträge verlieren."),
 ("b", "Beschäftigte: Bekommt eine Fabrik mehr Bestellungen aus dem EU-Ausland, kann sie zusätzliche Arbeitskräfte einstellen."),
 ("b", "Aber: Baut ein anderer Betrieb Stellen ab, können Menschen arbeitslos werden. Neue Stellen entstehen womöglich in einer ganz anderen Region."),
 ("l", "Lieferketten: Ein deutscher Fahrradhersteller kann Bremsen aus Italien zukaufen und sich auf den Bau der Fahrräder konzentrieren."),
 ("l", "Aber: Bezieht er alle Bremsen von einem einzigen Anbieter, kann ein Lieferausfall in Italien auch die Montage in Deutschland stoppen."),
 ("fazit", "Fazit: Dasselbe günstige Paar Schuhe kann für Käufer ein Vorteil sein und für die Beschäftigten eines konkurrierenden Betriebs den Arbeitsplatz gefährden."),
 ("fazit", "Freihandel schafft also Gewinner und Verlierer."),
 ("outro", "Danke fürs Zuschauen!"),
]

def tts_text(s):
    s = s.replace("BIP", "B I P").replace("EU-", "E U ").replace("US-Dollar", "U S Dollar")
    s = s.replace("These 1", "These eins").replace("These 2", "These zwei").replace("These 3", "These drei")
    s = s.replace("These 4", "These vier").replace("These 5", "These fünf").replace("These 6", "These sechs")
    s = s.replace("Finanz- und", "Finanz und").replace(" %", " Prozent")
    return s

GAP, SCENE_PAD = 0.45, 0.8

def build_audio():
    rate = None; chunks = []; t = 0.0; times = []; prev_scene = None
    for i, (sc, txt) in enumerate(SEGS):
        fn = os.path.join(WORK, "seg%02d.wav" % i)
        if not os.path.exists(fn):
            subprocess.run(["espeak-ng", "-v", VOICE, "-s", "148", "-w", fn, tts_text(txt)], check=True)
        with wave.open(fn) as w:
            rate = w.getframerate(); a = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
        pad = SCENE_PAD if sc != prev_scene else GAP
        if i == 0: pad = 0.7
        chunks.append(np.zeros(int(pad * rate), np.int16)); t += pad
        times.append((t, t + len(a) / rate)); chunks.append(a); t += len(a) / rate
        prev_scene = sc
    chunks.append(np.zeros(int(1.8 * rate), np.int16)); t += 1.8
    audio = np.concatenate(chunks)
    with wave.open(os.path.join(WORK, "voice.wav"), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(rate); w.writeframes(audio.tobytes())
    n = int(t * FPS)
    env = np.zeros(n)
    spf = rate / FPS
    af = audio.astype(np.float32) / 32768
    for f in range(n):
        seg = af[int(f * spf):int((f + 1) * spf)]
        env[f] = np.sqrt(np.mean(seg ** 2)) if len(seg) else 0
    env = np.clip(env / (np.percentile(env[env > 0.01], 90) + 1e-6), 0, 1) if (env > 0.01).any() else env
    return times, t, env

# ---------------- Helpers ----------------
def ease(x):
    x = max(0.0, min(1.0, x)); return x * x * (3 - 2 * x)
def clamp(x, a=0.0, b=1.0): return max(a, min(b, x))
def rr(d, box, r, fill, outline=None, width=1): d.rounded_rectangle(box, r, fill=fill, outline=outline, width=width)
def ctext(d, xy, s, font, fill, anchor="mm"): d.text(xy, s, font=font, fill=fill, anchor=anchor)
def wrap(d, s, font, maxw):
    words = s.split(); lines = []; cur = ""
    for w_ in words:
        tst = (cur + " " + w_).strip()
        if d.textlength(tst, font=font) <= maxw: cur = tst
        else: lines.append(cur); cur = w_
    if cur: lines.append(cur)
    return lines
def para(d, x, y, s, font, fill, maxw, lh):
    for i, ln in enumerate(wrap(d, s, font, maxw)): d.text((x, y + i * lh), ln, font=font, fill=fill)
    return y + len(wrap(d, s, font, maxw)) * lh
def gde(v, dec): return ("%.*f" % (dec, v)).replace(".", ",")
def star(d, cx, cy, r, fill):
    pts = []
    for k in range(10):
        a = -math.pi / 2 + k * math.pi / 5; rad = r if k % 2 == 0 else r * 0.42
        pts.append((cx + rad * math.cos(a), cy + rad * math.sin(a)))
    d.polygon(pts, fill=fill)

PURPLE = (88, 40, 120); TEAL = (0, 168, 150); GREEN = (40, 160, 70); RED = (210, 60, 60)
BOARD = (530, 50, 1870, 905)

def make_bg():
    im = Image.new("RGB", (W, H)); d = ImageDraw.Draw(im)
    for y in range(H):
        k = y / H; d.line([(0, y), (W, y)], fill=(int(150 + 80 * k), int(200 + 40 * k), int(245 + 5 * k)))
    d.ellipse((60, 40, 200, 180), fill=(255, 215, 80))
    d.ellipse((-300, 640, 900, 1150), fill=(120, 190, 110)); d.ellipse((500, 680, 2300, 1250), fill=(100, 175, 95))
    d.rectangle((0, 905, W, H), fill=(85, 150, 80))
    # Baum
    d.rectangle((40, 700, 70, 910), fill=(120, 80, 40)); d.ellipse((-20, 560, 130, 730), fill=(60, 140, 60))
    # Tafel mit Schatten
    x0, y0, x1, y1 = BOARD
    rr(d, (x0 + 10, y0 + 12, x1 + 10, y1 + 12), 28, (60, 90, 60))
    rr(d, (x0, y0, x1, y1), 28, (255, 255, 255), outline=PURPLE, width=6)
    return im
BG = None

def clouds(d, t):
    for i, (y, sp, sc) in enumerate([(120, 18, 1.0), (230, 11, 0.7), (60, 25, 0.8)]):
        x = (i * 700 + t * sp) % (W + 400) - 200
        if BOARD[0] - 150 < x < BOARD[2] + 50 and y > 40: pass
        for dx, dy, r in [(0, 0, 45), (50, -20, 55), (100, 0, 45), (50, 15, 45)]:
            r *= sc; d.ellipse((x + dx * sc - r, y + dy * sc - r, x + dx * sc + r, y + dy * sc + r), fill=(255, 255, 255))

# ---------------- Figur ----------------
SKIN = (241, 194, 155); SHIRT = (0, 150, 136); PANTS = (40, 50, 90); HAIR = (70, 40, 20)
def limb(d, p0, p1, w, col):
    d.line([p0, p1], fill=col, width=w); r = w / 2
    for p in (p0, p1): d.ellipse((p[0] - r, p[1] - r, p[0] + r, p[1] + r), fill=col)
def character(d, t, mouth, mode):
    cx, gy = 280, 912
    bob = math.sin(t * 2.2) * 4
    hip = gy - 200
    for s in (-1, 1):
        limb(d, (cx + s * 28, hip), (cx + s * 34, gy - 18), 40, PANTS)
        d.ellipse((cx + s * 34 - 32 + s * 10, gy - 34, cx + s * 34 + 32 + s * 10, gy), fill=(30, 30, 30))
    top = hip - 210 + bob
    sh = (cx, top + 35)
    # Arm links (hinten)
    la = math.radians(100 + 4 * math.sin(t * 1.7))
    le = (cx - 70 + 60 * math.cos(la) * 0 - 10, top + 40)
    limb(d, (cx - 62, top + 45), (cx - 85, top + 150), 30, SHIRT); limb(d, (cx - 85, top + 150), (cx - 88, top + 225), 26, SKIN)
    rr(d, (cx - 80, top, cx + 80, hip + 20), 40, SHIRT)
    d.polygon([(cx - 25, top + 2), (cx, top + 40), (cx + 25, top + 2)], fill=(255, 255, 255))
    # Arm rechts
    s0 = (cx + 62, top + 45)
    if mode == "point":
        a = math.radians(-28 + 5 * math.sin(t * 2.5)); L1, L2 = 110, 100
        e = (s0[0] + L1 * math.cos(a), s0[1] + L1 * math.sin(a)); h = (e[0] + L2 * math.cos(a - 0.15), e[1] + L2 * math.sin(a - 0.15))
    elif mode == "wave":
        e = (s0[0] + 70, s0[1] - 70); a = math.radians(-90 + 25 * math.sin(t * 9))
        h = (e[0] + 95 * math.cos(a), e[1] + 95 * math.sin(a))
    else:
        e = (cx + 88, top + 150); h = (cx + 92, top + 228)
    limb(d, s0, e, 30, SHIRT); limb(d, e, h, 26, SKIN); d.ellipse((h[0] - 18, h[1] - 18, h[0] + 18, h[1] + 18), fill=SKIN)
    # Kopf
    hy = top - 75; r = 78
    d.rectangle((cx - 16, hy + 60, cx + 16, top + 10), fill=SKIN)
    d.ellipse((cx - r, hy - r, cx + r, hy + r), fill=SKIN)
    d.ellipse((cx - r - 12, hy - 8, cx - r + 14, hy + 22), fill=SKIN); d.ellipse((cx + r - 14, hy - 8, cx + r + 12, hy + 22), fill=SKIN)
    d.chord((cx - r - 4, hy - r - 10, cx + r + 4, hy + r - 30), 180, 360, fill=HAIR)
    d.ellipse((cx - 20, hy - r - 22, cx + 40, hy - r + 20), fill=HAIR)
    blink = (t % 3.7) < 0.13
    for s in (-1, 1):
        ex = cx + s * 30 + 6
        if blink: d.line([(ex - 12, hy), (ex + 12, hy)], fill=(40, 30, 30), width=4)
        else:
            d.ellipse((ex - 14, hy - 16, ex + 14, hy + 16), fill="white"); d.ellipse((ex - 6 + 4, hy - 7, ex + 8, hy + 9), fill=(40, 30, 30))
        d.line([(ex - 14, hy - 28 - (4 if mouth > 0.6 else 0)), (ex + 14, hy - 30)], fill=HAIR, width=5)
    d.ellipse((cx + 2, hy + 8, cx + 18, hy + 26), fill=(225, 165, 130))
    mh = 4 + 26 * mouth
    if mouth < 0.08: d.arc((cx - 22, hy + 22, cx + 30, hy + 52), 20, 160, fill=(140, 40, 40), width=5)
    else: d.ellipse((cx - 16, hy + 42 - mh / 2, cx + 24, hy + 42 + mh / 2), fill=(140, 40, 40))
    for s in (-1, 1): d.ellipse((cx + s * 50 - 12, hy + 22, cx + s * 50 + 12, hy + 34), fill=(245, 165, 150))

# ---------------- Icons ----------------
def icon_shoe(d, cx, cy, s, col=(170, 60, 50)):
    p = lambda x, y: (cx + x * s, cy + y * s)
    d.polygon([p(-60, -10), p(-40, -45), p(-10, -45), p(5, -20), p(55, -5), p(65, 15), p(-60, 15)], fill=col)
    d.rectangle([p(-62, 15), p(67, 27)], fill=(40, 40, 40))
    for k in range(3): d.line([p(-28 + k * 10, -38 + k * 6), p(-14 + k * 10, -38 + k * 6)], fill="white", width=max(2, int(3 * s)))
def icon_factory(d, cx, cy, s, t=0):
    p = lambda x, y: (cx + x * s, cy + y * s)
    d.rectangle([p(35, -80), p(55, 0)], fill=(120, 120, 130))
    for k in range(3):
        ph = (t * 0.6 + k / 3) % 1
        r = (8 + 14 * ph) * s; x, y = p(45 + ph * 25, -90 - ph * 60)
        d.ellipse((x - r, y - r, x + r, y + r), fill=(200, 200, 205))
    d.polygon([p(-70, 40), p(-70, -20), p(-40, -45), p(-40, -20), p(-10, -45), p(-10, -20), p(20, -45), p(20, -20), p(70, -20), p(70, 40)], fill=(110, 90, 160))
    for k in range(3): d.rectangle([p(-58 + k * 40, -5), p(-38 + k * 40, 15)], fill=(255, 230, 120))
def icon_people(d, cx, cy, s, cols=((230, 120, 60), (0, 150, 136), (88, 40, 120))):
    for k, c in enumerate(cols):
        x = cx + (k - 1) * 48 * s; y = cy + (8 if k != 1 else 0) * s
        d.ellipse((x - 17 * s, y - 55 * s, x + 17 * s, y - 21 * s), fill=SKIN)
        d.rounded_rectangle((x - 25 * s, y - 18 * s, x + 25 * s, y + 40 * s), int(14 * s), fill=c)
def icon_bike(d, cx, cy, s, col=(30, 60, 110)):
    w = max(3, int(6 * s))
    for x in (-45, 45): d.ellipse((cx + (x - 30) * s, cy - 30 * s, cx + (x + 30) * s, cy + 30 * s), outline=(40, 40, 40), width=w)
    p = lambda x, y: (cx + x * s, cy + y * s)
    d.line([p(-45, 0), p(-10, -40), p(30, -40), p(45, 0)], fill=col, width=w); d.line([p(-45, 0), p(5, 0), p(-10, -40)], fill=col, width=w)
    d.line([p(5, 0), p(30, -40)], fill=col, width=w); d.line([p(-18, -52), p(2, -52)], fill=(40, 40, 40), width=w); d.line([p(30, -40), p(36, -58)], fill=col, width=w)
def icon_truck(d, x, y, s=1.0, label="PT"):
    p = lambda a, b: (x + a * s, y + b * s)
    rr(d, [p(0, -110), p(190, 0)], int(10 * s), (240, 240, 245), outline=(90, 90, 110), width=3)
    ctext(d, p(95, -55), label, F(int(34 * s), True), PURPLE)
    rr(d, [p(195, -80), p(265, 0)], int(12 * s), (210, 60, 60)); d.rectangle([p(215, -70), p(255, -40)], fill=(180, 220, 250))
    for a in (45, 150, 225):
        cx_, cy_ = p(a, 5); r = 22 * s
        d.ellipse((cx_ - r, cy_ - r, cx_ + r, cy_ + r), fill=(40, 40, 40)); d.ellipse((cx_ - r / 2.5, cy_ - r / 2.5, cx_ + r / 2.5, cy_ + r / 2.5), fill=(180, 180, 180))
def icon_pct(d, cx, cy, s):
    ctext(d, (cx, cy - 10 * s), "%", F(int(110 * s), True), RED); icon_people(d, cx, cy + 110 * s, 0.7 * s)
def icon_bip(d, cx, cy, s):
    for k, h in enumerate([40, 70, 100, 140]):
        d.rectangle((cx - 90 * s + k * 48 * s, cy + 70 * s - h * s, cx - 58 * s + k * 48 * s, cy + 70 * s), fill=TEAL)
    d.line([(cx - 100 * s, cy + 72 * s), (cx + 100 * s, cy + 72 * s)], fill=(40, 40, 40), width=4)
    ctext(d, (cx - 40 * s, cy - 60 * s), "€ $", F(int(48 * s), True), PURPLE)

# ---------------- Szenen ----------------
def title(d, s, sub=None):
    d.text((BOARD[0] + 50, BOARD[1] + 30), s, font=F(46, True), fill=PURPLE)
    if sub: d.text((BOARD[0] + 52, BOARD[1] + 88), sub, font=F(28), fill=(110, 110, 110))

def sc_intro(d, t, st, en):
    a = ease(t / 1.0)
    ctext(d, (1200, 130), "Freihandel im EU-Binnenmarkt", F(64, True), PURPLE)
    ctext(d, (1200, 200), "Erklärfilm · Wirtschaft Klasse 10", F(32), (110, 110, 110))
    # EU-Sterne
    cx, cy, R = 1620, 400, 105
    d.ellipse((cx - R - 40, cy - R - 40, cx + R + 40, cy + R + 40), fill=(0, 51, 153))
    for k in range(12):
        if t > 0.3 + k * 0.12:
            ang = -math.pi / 2 + k * math.pi / 6; star(d, cx + R * math.cos(ang), cy + R * math.sin(ang), 17, (255, 204, 0))
    # Strasse, Grenze, Lkw
    d.rectangle((BOARD[0] + 6, 720, BOARD[2] - 6, 800), fill=(90, 90, 95))
    for x in range(BOARD[0] + 30, BOARD[2] - 40, 90): d.rectangle((x, 757, x + 50, 763), fill="white")
    ctext(d, (800, 860), "Portugal", F(34, True), COL["Portugal"]); ctext(d, (1600, 860), "Deutschland", F(34, True), (30, 30, 30))
    bx = 1200
    d.rectangle((bx - 8, 600, bx + 8, 730), fill=(80, 80, 80))
    p = clamp((t - st[1][0] - 2.0) / 1.2)
    lift = math.radians(-80 * ease(p)); L = 200
    end = (bx - L * math.cos(lift), 640 + L * math.sin(lift))
    d.line([(bx, 640), end], fill=(220, 40, 40), width=18)
    for k in range(1, 5):
        q = (bx + (end[0] - bx) * k / 5, 640 + (end[1] - 640) * k / 5); d.ellipse((q[0] - 6, q[1] - 6, q[0] + 6, q[1] + 6), fill="white")
    rr(d, (bx + 40, 560, bx + 200, 620), 10, (255, 230, 80), outline=(60, 60, 60), width=3); ctext(d, (bx + 120, 590), "ZOLL", F(32, True), (40, 40, 40))
    if p > 0.6:
        d.line([(bx + 40, 560), (bx + 200, 620)], fill=RED, width=8); d.line([(bx + 40, 620), (bx + 200, 560)], fill=RED, width=8)
        ctext(d, (bx + 120, 530), "0 € Zoll", F(30, True), GREEN)
    tp = clamp((t - st[1][0]) / max(1, (st[1][1] - st[1][0]))); x = 560 + 1000 * ease(tp)
    if t < st[1][0]: x = 560
    if tp > 0 and x < 990 and p < 1: x = min(x, 900 + 100 * p)
    icon_truck(d, x, 745, 1.0, "PT → DE")
    return "wave" if t < st[0][1] else "point"

def sc_method(d, t, st, en):
    if t < st[1][0] - 0.3:
        ctext(d, (1200, 260), "Hat jedes Land gleich profitiert?", F(56, True), PURPLE)
        k = clamp((t - 2.5) / 0.8)
        if k > 0:
            for i, (nm, ic) in enumerate([("Bruttoinlandsprodukt (BIP)", icon_bip), ("Arbeitslosenquote", icon_pct)]):
                x = 900 + i * 600; ic(d, x, 520, max(0.1, ease(k))); ctext(d, (x, 760), nm, F(36, True), (40, 40, 40))
        return "point"
    title(d, "Zwei Indikatoren")
    for i, (nm, ic, txt) in enumerate([
        ("BIP", icon_bip, "Wert aller Waren und Dienstleistungen, die ein Land in einem Jahr herstellt (hier in Billionen US-Dollar)."),
        ("Arbeitslosenquote", icon_pct, "Anteil der Erwerbspersonen (in %), die keine Arbeit haben.")]):
        k = ease((t - st[1][0] - i * (st[1][1] - st[1][0]) * 0.5) / 0.6)
        if k <= 0: continue
        x0 = 600 + i * 640; y0 = 170 + (1 - k) * 60
        rr(d, (x0, y0, x0 + 600, y0 + 680), 24, (240, 248, 247), outline=TEAL, width=4)
        ic(d, x0 + 300, y0 + 190, 1.0); ctext(d, (x0 + 300, y0 + 400), nm, F(44, True), PURPLE)
        para(d, x0 + 40, y0 + 450, txt, F(32), (40, 40, 40), 520, 44)
    return "point"

PX0, PX1, PY0, PY1 = 700, 1800, 215, 625
def chart(d, t, st, kind, stat, thesis, tseg, highs, extra=None):
    names = STATS[stat]; vmax, step = SCALE[(kind, stat)]
    head = "Arbeitslosenquote in %" if kind == "alq" else "Bruttoinlandsprodukt in Billionen US-Dollar"
    d.text((BOARD[0] + 50, BOARD[1] + 25), "Statistik %d: %s" % (stat, head), font=F(40, True), fill=PURPLE)
    lx = BOARD[0] + 52
    for n in names:
        d.ellipse((lx, 128, lx + 26, 154), fill=COL[n]); d.text((lx + 36, 124), n, font=F(30, True), fill=(40, 40, 40)); lx += 60 + d.textlength(n, font=F(30, True)) + 30
    xs = lambda y: PX0 + (y - 1993) / 27 * (PX1 - PX0)
    ys = lambda v: PY1 - v / vmax * (PY1 - PY0)
    # Markierungen
    hk = ease((t - st[tseg][0]) / 0.6) if t >= st[tseg][0] else 0
    if hk > 0:
        for (a, b) in highs:
            d.rectangle((xs(a), PY0, xs(b), PY1), fill=(255, 240, 150))
    v = 0.0; dec = 0 if step >= 1 else 1
    while v <= vmax + 1e-9:
        y = ys(v); d.line([(PX0, y), (PX1, y)], fill=(200, 230, 228), width=2)
        d.text((PX0 - 14, y), gde(v, dec), font=F(24), fill=(80, 80, 80), anchor="rm"); v += step
    for yr in YEARS:
        d.line([(xs(yr), PY0), (xs(yr), PY1)], fill=(225, 240, 238), width=1)
        if yr % 2 == 1: d.text((xs(yr), PY1 + 12), str(yr), font=F(22), fill=(80, 80, 80), anchor="mt")
    d.line([(PX0, PY0), (PX0, PY1), (PX1, PY1)], fill=(60, 60, 60), width=3)
    if hk > 0:
        for (a, b) in highs:
            lab = str(int(round((a + b) / 2))) if b - a <= 1.01 else "%d–%d" % (round(a + 0.5), round(b - 0.5))
            d.text(((xs(a) + xs(b)) / 2, PY0 - 6), lab, font=F(22, True), fill=(180, 120, 0), anchor="mb")
    p = ease(t / 3.0) * 27
    for n in names:
        vals = D[kind][n]; pts = [(xs(YEARS[i]), ys(vals[i])) for i in range(int(p) + 1)]
        fr = p - int(p)
        if int(p) < 27 and fr > 0:
            i = int(p); pts.append((xs(YEARS[i]) + fr * (xs(YEARS[i + 1]) - xs(YEARS[i])), ys(vals[i] + fr * (vals[i + 1] - vals[i]))))
        if len(pts) > 1: d.line(pts, fill=COL[n], width=5, joint="curve")
        for (x, y) in pts[:int(p) + 1]: d.ellipse((x - 7, y - 7, x + 7, y + 7), fill=COL[n])
    if extra: extra(d, t, xs, ys)
    # Thesen-Karte
    ct = max(st[tseg][0], 3.0)
    if t >= ct:
        k = ease((t - ct) / 0.5); y0 = 690 + (1 - k) * 80
        rr(d, (580, y0, 1820, y0 + 190), 20, (245, 240, 252), outline=PURPLE, width=4)
        d.rectangle((580, y0 + 20, 594, y0 + 170), fill=PURPLE)
        zu = "Diagramm Arbeitslosenquote" if kind == "alq" else "Diagramm BIP"
        d.text((620, y0 + 18), "These %d  →  gehört zu: %s" % (thesis, zu), font=F(30, True), fill=PURPLE)
        para(d, 620, y0 + 64, THESEN[thesis], F(29), (30, 30, 30), 1000, 38)
        if t > ct + 1.8:
            s = 1 + 0.4 * (1 - ease((t - ct - 1.8) / 0.3))
            w2, h2 = 130 * s, 44 * s; cx, cy = 1720, y0 + 120
            rr(d, (cx - w2, cy - h2, cx + w2 * 0.6, cy + h2), 16, GREEN)
            ctext(d, (cx - w2 * 0.2, cy), "✓ stimmt", F(int(36 * s), True), "white")
    return "point"

def ex_s1a(d, t, xs, ys):
    pass

SCENES = {
 "intro": sc_intro, "method": sc_method,
 "s1a": lambda d, t, st, en: chart(d, t, st, "alq", 1, 1, 2, [(2014.5, 2020.5)]),
 "s1b": lambda d, t, st, en: chart(d, t, st, "bip", 1, 2, 1, [(2008.5, 2009.5), (2010.5, 2011.5)]),
 "s2a": lambda d, t, st, en: chart(d, t, st, "alq", 2, 3, 1, [(2008.5, 2013.5)]),
 "s2b": lambda d, t, st, en: chart(d, t, st, "bip", 2, 4, 0, [(2007.5, 2008.5), (2014.5, 2015.5)]),
 "s3a": lambda d, t, st, en: chart(d, t, st, "alq", 3, 5, 1, [(2011.5, 2012.5)]),
 "s3b": lambda d, t, st, en: chart(d, t, st, "bip", 3, 6, 0, [(1992.6, 1993.5), (2019.5, 2020.4)]),
}

def sc_zf(d, t, st, en):
    title(d, "Zwischenfazit", "Der Binnenmarkt wirkt nicht überall gleich")
    rows = [((25, 25, 25), "Kernländer (z. B. Deutschland)", "stabil – BIP steigt, Arbeitslosigkeit sinkt"),
            (COL["Spanien"], "Südeuropa (Spanien, Griechenland)", "von Finanz- und Eurokrise hart getroffen"),
            (COL["Polen"], "Osteuropa (Polen, Rumänien)", "holen kräftig auf")]
    dur = st[0][1] - st[0][0]
    for i, (c, a, b) in enumerate(rows):
        k = ease((t - st[0][0] - dur * (0.28 + 0.2 * i)) / 0.5)
        if k <= 0: continue
        y = 240 + i * 200; x = 620 + (1 - k) * 60
        rr(d, (x, y, 1800, y + 160), 22, (245, 248, 248), outline=c, width=5)
        d.ellipse((x + 30, y + 50, x + 90, y + 110), fill=c)
        d.text((x + 120, y + 30), a, font=F(40, True), fill=(30, 30, 30)); d.text((x + 120, y + 90), b, font=F(34), fill=(70, 70, 70))
    return "point"
def sc_p2(d, t, st, en):
    ctext(d, (1200, 190), "Teil 2: Freihandel", F(64, True), PURPLE)
    ctext(d, (1200, 270), "Chancen und Grenzen aus vier Perspektiven", F(36), (90, 90, 90))
    items = [("Käufer", lambda x, y: icon_shoe(d, x, y, 1.3)), ("Unternehmen", lambda x, y: icon_factory(d, x, y, 1.0, t)),
             ("Beschäftigte", lambda x, y: icon_people(d, x, y + 10, 1.2)), ("Lieferketten", lambda x, y: icon_bike(d, x, y, 1.1))]
    for i, (nm, f) in enumerate(items):
        k = ease((t - 2.0 - i * 0.7) / 0.4)
        if k <= 0: continue
        x = 750 + i * 300; rr(d, (x - 130, 380, x + 130, 720), 24, (240, 248, 247), outline=TEAL, width=4)
        f(x, 520); ctext(d, (x, 660), nm, F(32, True), (40, 40, 40))
    return "point"
PERSP = {
 "k": ("Käuferinnen und Käufer", lambda d, t: icon_shoe(d, 1720, 110, 0.9),
       "Wer in Düsseldorf Schuhe kauft, kann auch Modelle aus Portugal wählen. Mehr Wettbewerb kann die Preise senken.",
       "Verschwinden kleine Schuhläden, weil sie preislich kaum mithalten können, gibt es vor Ort weniger Auswahl und Beratung."),
 "u": ("Unternehmen", lambda d, t: icon_factory(d, 1720, 125, 0.75, t),
       "Eine portugiesische Schuhfabrik kann in mehreren EU-Ländern Kunden gewinnen. Produziert sie mehr Paare, sinken die Kosten pro Paar.",
       "Der größere Markt bringt auch neue Konkurrenten. Wer bei Preis oder Qualität zurückfällt, kann Aufträge verlieren."),
 "b": ("Beschäftigte", lambda d, t: icon_people(d, 1720, 125, 0.9),
       "Bekommt eine Fabrik mehr Bestellungen aus dem EU-Ausland, kann sie zusätzliche Arbeitskräfte einstellen.",
       "Baut ein anderer Betrieb Stellen ab, können Menschen arbeitslos werden. Neue Stellen entstehen womöglich in einer anderen Region."),
 "l": ("Lieferketten", lambda d, t: icon_bike(d, 1720, 120, 0.9),
       "Ein deutscher Fahrradhersteller kann Bremsen aus Italien zukaufen und sich auf den Bau der Fahrräder konzentrieren.",
       "Bezieht er alle Bremsen von einem einzigen Anbieter, kann ein Lieferausfall in Italien auch die Montage in Deutschland stoppen."),
}
def make_persp(key):
    nm, ic, ch, gr = PERSP[key]
    def f(d, t, st, en):
        title(d, "Perspektive: " + nm); ic(d, t)
        for i, (lab, txt, c, bg, sym) in enumerate([("Chancen", ch, GREEN, (235, 248, 238), "+"), ("Grenzen & Risiken", gr, RED, (252, 236, 236), "–")]):
            k = ease((t - st[i][0] + 0.2) / 0.5)
            if k <= 0: continue
            x0 = 590 + i * 640; y0 = 210 + (1 - k) * 60
            rr(d, (x0, y0, x0 + 610, y0 + 650), 24, bg, outline=c, width=5)
            d.ellipse((x0 + 30, y0 + 30, x0 + 100, y0 + 100), fill=c); ctext(d, (x0 + 65, y0 + 63), sym, F(56, True), "white")
            d.text((x0 + 120, y0 + 42), lab, font=F(42, True), fill=c)
            para(d, x0 + 40, y0 + 150, txt, F(36), (30, 30, 30), 530, 50)
        return "point"
    return f
def sc_fazit(d, t, st, en):
    title(d, "Fazit")
    icon_shoe(d, 1210, 330, 2.2)
    ctext(d, (1210, 440), "dasselbe günstige Paar Schuhe", F(32, True), (60, 60, 60))
    for i, (lab, txt, c, bg) in enumerate([("Käufer", "günstiger Preis → Vorteil", GREEN, (235, 248, 238)),
                                            ("Beschäftigte eines Konkurrenzbetriebs", "Arbeitsplatz in Gefahr", RED, (252, 236, 236))]):
        k = ease((t - st[0][0] - 3.0 - i * 3.5) / 0.5)
        if k <= 0: continue
        x0 = 600 + i * 640
        rr(d, (x0, 500, x0 + 600, 700), 22, bg, outline=c, width=5)
        ctext(d, (x0 + 300, 560), lab, F(32, True), c); ctext(d, (x0 + 300, 630), txt, F(36), (30, 30, 30))
    if t > st[1][0]:
        k = ease((t - st[1][0]) / 0.5)
        rr(d, (700, 740, 1720, 850), 30, PURPLE); ctext(d, (1210, 795), "Freihandel schafft Gewinner und Verlierer.", F(int(40 * (0.8 + 0.2 * k)), True), "white")
    return "point"
def sc_outro(d, t, st, en):
    ctext(d, (1200, 330), "Danke fürs Zuschauen!", F(76, True), PURPLE)
    for k in range(12):
        ang = -math.pi / 2 + k * math.pi / 6 + t * 0.3; star(d, 1200 + 330 * math.cos(ang), 330 + 200 * math.sin(ang), 18, (255, 204, 0))
    for i, s in enumerate(["Quellen: teacheconomy.de (Joachim Herz Stiftung) – interaktive Statistik „EU-Binnenmarkt“,",
                           "Erklärfilm „Freihandel“; Europäische Kommission – Der Binnenmarkt.",
                           "Werte aus den Diagrammen abgelesen (Näherungswerte)."]):
        ctext(d, (1200, 640 + i * 44), s, F(28), (90, 90, 90))
    return "wave"
SCENES.update({"zf": sc_zf, "p2": sc_p2, "fazit": sc_fazit, "outro": sc_outro})
for k in PERSP: SCENES[k] = make_persp(k)

# ---------------- Zeitachse ----------------
def scene_table(times, total):
    order = []
    for i, (sc, _) in enumerate(SEGS):
        if not order or order[-1][0] != sc: order.append([sc, []])
        order[-1][1].append(i)
    tab = []
    for j, (sc, idx) in enumerate(order):
        start = 0.0 if j == 0 else times[idx[0]][0] - SCENE_PAD * 0.6
        tab.append([sc, start, None, idx])
    for j in range(len(tab)): tab[j][2] = tab[j + 1][1] if j + 1 < len(tab) else total
    return tab

def chunks_for(text):
    parts = [p for p in re.split(r"(?<=[.!?:])\s+", text) if p]
    out = []
    for p in parts:
        if out and len(out[-1]) + len(p) < 70: out[-1] += " " + p
        else: out.append(p)
    return out

def subtitle(d, t, times):
    for i, (a, b) in enumerate(times):
        if a - 0.1 <= t <= b + 0.35:
            ch = chunks_for(SEGS[i][1]); tot = sum(len(c) for c in ch); acc = 0; cur = ch[-1]
            for c in ch:
                acc += len(c)
                if t <= a + (b - a) * acc / tot: cur = c; break
            f = F(36, True); lines = wrap(d, cur, f, 1700)
            hh = 30 + 48 * len(lines)
            rr(d, (90, 1060 - hh, 1830, 1060), 20, (20, 20, 40))
            for k, ln in enumerate(lines): ctext(d, (960, 1060 - hh + 15 + 24 + 48 * k), ln, f, "white")
            return

def render_frame(f, ctx):
    global BG
    times, tab, env = ctx
    t = f / FPS
    if BG is None: BG = make_bg()
    im = BG.copy(); d = ImageDraw.Draw(im)
    clouds(d, t)
    rr(d, BOARD, 28, (255, 255, 255), outline=PURPLE, width=6)
    mode = "idle"
    for sc, a, b, idx in tab:
        if a <= t < b or (sc == tab[-1][0] and t >= a):
            st = [(times[i][0] - a, times[i][1] - a) for i in idx]
            mode = SCENES[sc](d, t - a, st, b - a) or "idle"
            # Szenenuebergang: kurzer weisser Wisch
            if t - a < 0.35 and a > 0:
                k = 1 - (t - a) / 0.35
                ov = Image.new("RGBA", (W, H), (0, 0, 0, 0)); od = ImageDraw.Draw(ov)
                od.rounded_rectangle(BOARD, 28, fill=(255, 255, 255, int(255 * k)))
                im.paste(ov, (0, 0), ov); d = ImageDraw.Draw(im)
            break
    m = env[f] if f < len(env) else 0
    character(d, t, float(m), mode)
    subtitle(d, t, times)
    return im

def worker(args):
    a, b, part, ctx = args
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "%dx%d" % (W, H), "-r", str(FPS),
           "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", part]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for f in range(a, b): p.stdin.write(render_frame(f, ctx).tobytes())
    p.stdin.close(); p.wait()
    return part

if __name__ == "__main__":
    times, total, env = build_audio()
    tab = scene_table(times, total)
    n = int(total * FPS)
    print("Dauer %.1fs, %d Frames" % (total, n))
    if len(sys.argv) > 1 and sys.argv[1] == "preview":
        ctx = (times, tab, env)
        for sc, a, b, idx in tab:
            render_frame(int((a + b - a - 1.0) * FPS), ctx).save(os.path.join(WORK, "prev_%s.png" % sc))
        sys.exit()
    nparts = 8; step = (n + nparts - 1) // nparts
    jobs = [(i * step, min(n, (i + 1) * step), os.path.join(WORK, "part%d.mp4" % i), (times, tab, env)) for i in range(nparts)]
    with Pool(4) as pool: parts = pool.map(worker, jobs)
    with open(os.path.join(WORK, "list.txt"), "w") as fh:
        for p in parts: fh.write("file '%s'\n" % p)
    out = os.path.join(HERE, "Erklaerfilm_Freihandel_EU_Binnenmarkt.mp4")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", os.path.join(WORK, "list.txt"),
                    "-i", os.path.join(WORK, "voice.wav"), "-c:v", "copy", "-c:a", "aac", "-b:a", "128k", "-ar", "44100",
                    "-af", "volume=1.4", "-shortest", out], check=True)
    print("OK", out)
