# -*- coding: utf-8 -*-
"""2D-Erklaerfilm: Freihandel im EU-Binnenmarkt (Pillow + Piper-TTS + ffmpeg)."""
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
SKIN = (241, 194, 155); SHIRT = (0, 150, 136); PANTS = (40, 50, 90); HAIR = (70, 40, 20)
VOICE_MODEL = "/tmp/claude-0/voices/vits-piper-de_DE-thorsten-high/de_DE-thorsten-high.onnx"

THESEN = {
 1: "Zwischen 2015 und 2020 lag die Arbeitslosenquote in Frankreich höher als in Deutschland und niedriger als in Italien.",
 2: "Wenn das deutsche BIP stieg, stieg im selben Jahr meistens auch das französische BIP.",
 3: "Von 2009 bis 2013 stieg die Arbeitslosenquote in Spanien und Griechenland stark an und erreichte in beiden Ländern 2013 ihren Höchststand.",
 4: "Sowohl in Spanien als auch in Griechenland war das BIP 2015 niedriger als 2008.",
 5: "Im Jahr 2012 hatte Portugal mit rund 15 % eine höhere Arbeitslosenquote als Polen mit rund 10 % und Deutschland mit rund 5 %.",
 6: "Polen und Portugal hatten 1993 ein ähnlich hohes BIP. Bis 2020 war das polnische BIP auf etwa das Zweieinhalbfache des portugiesischen gestiegen.",
}

# ---------------- Drehbuch: (Szene, Untertitel, Gesichtsausdruck) ----------------
SEGS = [
 ("intro", "Hallo! Heute geht's um Freihandel im EU-Binnenmarkt. Klingt trocken? Keine Sorge, wir haben einen Lkw dabei.", "happy"),
 ("intro", "Seit 1993 gibt es zwischen den EU-Ländern keine Zölle mehr. Schranke hoch, und der Lkw fährt einfach durch!", "happy"),
 ("method", "Aber profitieren alle Länder gleich? Wir checken zwei Werte: das BIP, also wie viel ein Land erwirtschaftet, und die Arbeitslosenquote.", "normal"),
 ("s1", "Statistik eins: Deutschland, Frankreich und Italien.", "normal"),
 ("s1", "These 1: Zwischen 2015 und 2020 lag die Arbeitslosenquote in Frankreich höher als in Deutschland und niedriger als in Italien.", "normal"),
 ("s1", "Die gehört zum Diagramm Arbeitslosenquote. Und sie stimmt: Grün liegt immer zwischen Schwarz und Gelb.", "normal"),
 ("s1", "These 2: Wenn das deutsche BIP stieg, stieg im selben Jahr meistens auch das französische BIP.", "normal"),
 ("s1", "Die gehört zum BIP-Diagramm. Stimmt! Die beiden laufen im Gleichschritt, wie beste Freunde.", "happy"),
 ("s2", "Statistik zwei: Spanien, Griechenland und Rumänien.", "normal"),
 ("s2", "These 3: Von 2009 bis 2013 stieg die Arbeitslosenquote in Spanien und Griechenland stark an und erreichte in beiden Ländern 2013 ihren Höchststand.", "normal"),
 ("s2", "Die gehört zum Diagramm Arbeitslosenquote. Stimmt, über ein Viertel ohne Job. Autsch! Das war die Eurokrise.", "shock"),
 ("s2", "These 4: Sowohl in Spanien als auch in Griechenland war das BIP 2015 niedriger als 2008.", "normal"),
 ("s2", "Die gehört zum BIP-Diagramm. Stimmt! Und Rumänien wächst langsam, aber sicher.", "normal"),
 ("s3", "Statistik drei: Deutschland, Portugal und Polen.", "normal"),
 ("s3", "These 5: Im Jahr 2012 hatte Portugal mit rund 15 % eine höhere Arbeitslosenquote als Polen mit rund 10 % und Deutschland mit rund 5 %.", "normal"),
 ("s3", "Die gehört zum Diagramm Arbeitslosenquote. Stimmt, das sieht man bei 2012 genau.", "normal"),
 ("s3", "These 6: Polen und Portugal hatten 1993 ein ähnlich hohes BIP. Bis 2020 war das polnische BIP auf etwa das Zweieinhalbfache des portugiesischen gestiegen.", "normal"),
 ("s3", "Die gehört zum BIP-Diagramm. Stimmt! Krasse Aufholjagd von Polen.", "happy"),
 ("frei", "Und was heißt Freihandel im Alltag? Käufer bekommen mehr Auswahl und bessere Preise, zum Beispiel Schuhe aus Portugal. Aber kleine Läden vor Ort können verschwinden.", "normal"),
 ("frei", "Unternehmen finden Kunden in der ganzen EU, aber auch mehr Konkurrenz. Beschäftigte bekommen neue Jobs, oder verlieren ihren, wenn ihr Betrieb nicht mithält.", "normal"),
 ("frei", "Und Lieferketten: Bremsen aus Italien sind praktisch, bis der einzige Lieferant ausfällt. Dann steht die Fahrradfabrik in Deutschland still.", "shock"),
 ("fazit", "Fazit: Dasselbe billige Paar Schuhe freut den Käufer und kann im Nachbarbetrieb Jobs kosten. Freihandel hat Gewinner und Verlierer.", "normal"),
 ("outro", "Danke fürs Zuschauen! Und jetzt: ab zum Schuhe kaufen.", "happy"),
]

def tts_text(s):
    s = s.replace("BIP", "Be I Pe").replace("EU-", "E U ").replace("Lkw", "L K W").replace("geht's", "geht es")
    for a, b in [("1", "eins"), ("2", "zwei"), ("3", "drei"), ("4", "vier"), ("5", "fünf"), ("6", "sechs")]:
        s = s.replace("These " + a, "These " + b)
    return s.replace(" %", " Prozent")

GAP, SCENE_PAD = 0.2, 0.45

def build_audio():
    rate = None; chunks = []; t = 0.0; times = []; prev = None
    for i, (sc, txt, _) in enumerate(SEGS):
        fn = os.path.join(WORK, "p%02d.wav" % i)
        if not os.path.exists(fn):
            subprocess.run([sys.executable, "-m", "piper", "-m", VOICE_MODEL, "-f", fn, "--length-scale", "0.86",
                            "--sentence-silence", "0.12"], input=tts_text(txt).encode(), check=True, capture_output=True)
        with wave.open(fn) as w:
            rate = w.getframerate(); a = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
        pad = 0.5 if i == 0 else (SCENE_PAD if sc != prev else GAP)
        chunks.append(np.zeros(int(pad * rate), np.int16)); t += pad
        times.append((t, t + len(a) / rate)); chunks.append(a); t += len(a) / rate; prev = sc
    chunks.append(np.zeros(int(1.5 * rate), np.int16)); t += 1.5
    audio = np.concatenate(chunks)
    with wave.open(os.path.join(WORK, "voice.wav"), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(rate); w.writeframes(audio.tobytes())
    n = int(t * FPS); spf = rate / FPS; af = audio.astype(np.float32) / 32768
    env = np.array([np.sqrt(np.mean(af[int(f * spf):int((f + 1) * spf)] ** 2)) if int(f * spf) < len(af) else 0 for f in range(n)])
    env = np.clip(env / (np.percentile(env[env > 0.01], 85) + 1e-6), 0, 1)
    return times, t, env

def music(total):
    """Leise, froehliche Hintergrundmusik (synthetisch)."""
    sr = 22050; n = int(total * sr); tt = np.arange(n) / sr; out = np.zeros(n, np.float32)
    bpm = 112; beat = 60 / bpm
    prog = [[261.6, 329.6, 392.0], [220.0, 261.6, 329.6], [174.6, 220.0, 261.6], [196.0, 246.9, 293.7]]
    mel = [523.3, 587.3, 659.3, 784.0, 659.3, 587.3, 523.3, 440.0]
    for k in range(int(total / beat) + 1):
        s0 = int(k * beat * sr); s1 = min(n, s0 + int(beat * sr))
        if s0 >= n: break
        seg = tt[s0:s1] - tt[s0]; env = np.exp(-seg * 3.5)
        chord = prog[(k // 4) % 4]
        if k % 2 == 0:
            for fq in chord: out[s0:s1] += 0.05 * np.sin(2 * np.pi * fq * seg) * env
        out[s0:s1] += 0.07 * np.sin(2 * np.pi * chord[0] / 2 * seg) * np.exp(-seg * 6)
        if k % 4 in (1, 3): out[s0:s1] += 0.025 * np.sin(2 * np.pi * mel[(k // 2) % 8] * seg) * np.exp(-seg * 8)
    out = out / (np.abs(out).max() + 1e-6) * 0.9
    fade = np.minimum(1, np.minimum(tt / 1.0, (total - tt) / 2.0)); out *= np.clip(fade, 0, 1)
    with wave.open(os.path.join(WORK, "music.wav"), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr); w.writeframes((out * 32767).astype(np.int16).tobytes())

# ---------------- Figur mit Mimik ----------------
def limb(d, p0, p1, w, col):
    d.line([p0, p1], fill=col, width=w); r = w / 2
    for p in (p0, p1): d.ellipse((p[0] - r, p[1] - r, p[0] + r, p[1] + r), fill=col)
def character(d, t, mouth, mode, expr):
    cx, gy = 280, 912
    hop = abs(math.sin(t * 4.0)) * 14 if expr == "happy" and mouth < 0.05 else 0
    bob = math.sin(t * 2.6) * 4 - hop
    hip = gy - 200 + (bob if hop else 0)
    for s in (-1, 1):
        limb(d, (cx + s * 28, hip), (cx + s * 34, gy - 18), 40, PANTS)
        d.ellipse((cx + s * 34 - 32 + s * 10, gy - 34, cx + s * 34 + 32 + s * 10, gy), fill=(30, 30, 30))
    top = hip - 210 + bob
    limb(d, (cx - 62, top + 45), (cx - 85, top + 150), 30, SHIRT); limb(d, (cx - 85, top + 150), (cx - 88, top + 225), 26, SKIN)
    rr(d, (cx - 80, top, cx + 80, hip + 20), 40, SHIRT)
    d.polygon([(cx - 25, top + 2), (cx, top + 40), (cx + 25, top + 2)], fill=(255, 255, 255))
    star(d, cx + 40, top + 80, 18, (255, 204, 0))
    s0 = (cx + 62, top + 45)
    if mode == "point":
        a = math.radians(-28 + 6 * math.sin(t * 2.5)); e = (s0[0] + 110 * math.cos(a), s0[1] + 110 * math.sin(a))
        h = (e[0] + 100 * math.cos(a - 0.15), e[1] + 100 * math.sin(a - 0.15))
    elif mode == "wave":
        e = (s0[0] + 70, s0[1] - 70); a = math.radians(-90 + 25 * math.sin(t * 9)); h = (e[0] + 95 * math.cos(a), e[1] + 95 * math.sin(a))
    else:
        e = (cx + 88, top + 150); h = (cx + 92, top + 228)
    if expr == "shock":
        e = (s0[0] + 30, s0[1] - 90); h = (cx + 60, top - 150)
    limb(d, s0, e, 30, SHIRT); limb(d, e, h, 26, SKIN); d.ellipse((h[0] - 18, h[1] - 18, h[0] + 18, h[1] + 18), fill=SKIN)
    hy = top - 75; r = 78
    d.rectangle((cx - 16, hy + 60, cx + 16, top + 10), fill=SKIN)
    d.ellipse((cx - r, hy - r, cx + r, hy + r), fill=SKIN)
    d.ellipse((cx - r - 12, hy - 8, cx - r + 14, hy + 22), fill=SKIN); d.ellipse((cx + r - 14, hy - 8, cx + r + 12, hy + 22), fill=SKIN)
    d.chord((cx - r - 4, hy - r - 10, cx + r + 4, hy + r - 30), 180, 360, fill=HAIR)
    d.ellipse((cx - 20, hy - r - 22, cx + 40, hy - r + 20), fill=HAIR)
    blink = (t % 3.3) < 0.12
    for s in (-1, 1):
        ex = cx + s * 30 + 6
        if expr == "shock":
            d.ellipse((ex - 18, hy - 20, ex + 18, hy + 20), fill="white"); d.ellipse((ex - 6, hy - 6, ex + 6, hy + 6), fill=(40, 30, 30))
            d.line([(ex - 14, hy - 42), (ex + 14, hy - 46 + s * 4)], fill=HAIR, width=6)
        elif blink:
            d.line([(ex - 12, hy), (ex + 12, hy)], fill=(40, 30, 30), width=4)
        elif expr == "happy" and mouth < 0.1:
            d.arc((ex - 14, hy - 8, ex + 14, hy + 16), 200, 340, fill=(40, 30, 30), width=5)
            d.line([(ex - 14, hy - 30), (ex + 14, hy - 33)], fill=HAIR, width=5)
        else:
            d.ellipse((ex - 14, hy - 16, ex + 14, hy + 16), fill="white"); d.ellipse((ex - 2, hy - 7, ex + 8, hy + 9), fill=(40, 30, 30))
            d.line([(ex - 14, hy - 28 - (5 if mouth > 0.6 else 0)), (ex + 14, hy - 30)], fill=HAIR, width=5)
    d.ellipse((cx + 2, hy + 8, cx + 18, hy + 26), fill=(225, 165, 130))
    if expr == "shock":
        mh = 18 + 16 * mouth; d.ellipse((cx - 8, hy + 40 - mh / 2, cx + 20, hy + 40 + mh / 2), fill=(140, 40, 40))
        d.polygon([(cx + 92, hy - 40), (cx + 82, hy - 14), (cx + 102, hy - 14)], fill=(120, 190, 255))
        d.ellipse((cx + 81, hy - 26, cx + 103, hy - 4), fill=(120, 190, 255))
    elif mouth < 0.08:
        d.chord((cx - 26, hy + 14, cx + 34, hy + 56), 10, 170, fill=(140, 40, 40))
        if expr == "happy": d.chord((cx - 16, hy + 40, cx + 24, hy + 58), 200, 340, fill=(230, 110, 110))
    else:
        mh = 6 + 28 * mouth; d.ellipse((cx - 18, hy + 40 - mh / 2, cx + 26, hy + 40 + mh / 2), fill=(140, 40, 40))
    for s in (-1, 1): d.ellipse((cx + s * 50 - 12, hy + 22, cx + s * 50 + 12, hy + 34), fill=(245, 150, 140))

def bubble(d, x, y, text, k, col=(255, 255, 255), fg=(40, 40, 40), tail=(0, 60), size=34):
    if k <= 0: return
    f = F(int(size * (0.6 + 0.4 * k)), True); w = d.textlength(text, font=f) + 44; h = size * 1.7
    rr(d, (x - w / 2, y - h / 2, x + w / 2, y + h / 2), 22, col, outline=(40, 40, 40), width=4)
    tx, ty = tail
    d.polygon([(x - 14, y + h / 2 - 3), (x + 14, y + h / 2 - 3), (x + tx, y + h / 2 + ty * 0.5)], fill=col)
    d.line([(x - 14, y + h / 2), (x + tx, y + h / 2 + ty * 0.5), (x + 14, y + h / 2)], fill=(40, 40, 40), width=4)
    ctext(d, (x, y), text, f, fg)
def burst(d, x, y, text, k, col=(255, 90, 60), sc=1.0):
    if k <= 0: return
    R = 95 * sc * (0.5 + 0.5 * k); pts = []
    for i in range(24):
        a = i * math.pi / 12 + 0.2; rad = R if i % 2 == 0 else R * 0.68
        pts.append((x + rad * 1.35 * math.cos(a), y + rad * math.sin(a)))
    d.polygon(pts, fill=col, outline=(60, 20, 20)); ctext(d, (x, y), text, F(int(34 * (0.5 + 0.5 * k)), True), "white")

# ---------------- Szenen ----------------
def title(d, s, sub=None):
    d.text((BOARD[0] + 50, BOARD[1] + 28), s, font=F(46, True), fill=PURPLE)
    if sub: d.text((BOARD[0] + 52, BOARD[1] + 86), sub, font=F(28), fill=(110, 110, 110))

def sc_intro(d, t, st, en):
    ctext(d, (1200, 130), "Freihandel im EU-Binnenmarkt", F(64, True), PURPLE)
    ctext(d, (1200, 200), "Erklärfilm · Wirtschaft Klasse 10", F(32), (110, 110, 110))
    cx, cy, R = 1620, 400, 105
    d.ellipse((cx - R - 40, cy - R - 40, cx + R + 40, cy + R + 40), fill=(0, 51, 153))
    for k in range(12):
        if t > 0.2 + k * 0.08:
            ang = -math.pi / 2 + k * math.pi / 6 + t * 0.4; star(d, cx + R * math.cos(ang), cy + R * math.sin(ang), 17, (255, 204, 0))
    d.rectangle((BOARD[0] + 6, 720, BOARD[2] - 6, 800), fill=(90, 90, 95))
    for x in range(BOARD[0] + 30, BOARD[2] - 40, 90): d.rectangle((x, 757, x + 50, 763), fill="white")
    ctext(d, (800, 860), "Portugal", F(34, True), COL["Portugal"]); ctext(d, (1600, 860), "Deutschland", F(34, True), (30, 30, 30))
    bx = 1200; s1 = st[1][0]
    d.rectangle((bx - 8, 600, bx + 8, 730), fill=(80, 80, 80))
    p = clamp((t - s1 - 1.6) / 0.8); lift = math.radians(-80 * ease(p)); L = 150
    end = (bx - L * math.cos(lift), 640 + L * math.sin(lift))
    d.line([(bx, 640), end], fill=(220, 40, 40), width=18)
    for k in range(1, 5):
        q = (bx + (end[0] - bx) * k / 5, 640 + (end[1] - 640) * k / 5); d.ellipse((q[0] - 6, q[1] - 6, q[0] + 6, q[1] + 6), fill="white")
    rr(d, (bx + 40, 560, bx + 200, 620), 10, (255, 230, 80), outline=(60, 60, 60), width=3); ctext(d, (bx + 120, 590), "ZOLL", F(32, True), (40, 40, 40))
    if p > 0.6:
        d.line([(bx + 40, 560), (bx + 200, 620)], fill=RED, width=8); d.line([(bx + 40, 620), (bx + 200, 560)], fill=RED, width=8)
        ctext(d, (bx + 120, 530), "0 € Zoll!", F(30, True), GREEN)
    # Lkw: wartet, hupt, faehrt durch
    if t < s1: x = 560 + 200 * ease(t / 2.5)
    else: x = 760 + 1040 * ease((t - s1 - 2.2) / 2.0)
    shake = math.sin(t * 40) * 3 if s1 + 0.5 < t < s1 + 1.8 else 0
    icon_truck(d, x, 745 + shake, 1.0, "Schuhe")
    if s1 + 0.4 < t < s1 + 2.0: bubble(d, x + 230, 600, "HUP HUP!", ease((t - s1 - 0.4) / 0.2), (255, 240, 120), size=30, tail=(-20, 40))
    if t > s1 + 3.2 and x > 1300: bubble(d, x + 140, 610, "Juhuu!", ease((t - s1 - 3.2) / 0.2), size=28, tail=(-20, 40))
    return "wave" if t < st[0][1] else "point"

def sc_method(d, t, st, en):
    ctext(d, (1200, 140), "Profitieren alle gleich?", F(56, True), PURPLE)
    for i, (nm, ic, txt) in enumerate([
        ("BIP", icon_bip, "Wert aller Waren & Dienst-\nleistungen eines Landes pro Jahr"),
        ("Arbeitslosenquote", icon_pct, "Anteil der Erwerbspersonen\nohne Arbeit (in %)")]):
        k = ease((t - st[0][0] - 2.2 - i * 2.8) / 0.4)
        if k <= 0: continue
        x0 = 620 + i * 630; y0 = 230 + (1 - k) * 60
        rr(d, (x0, y0, x0 + 590, y0 + 620), 24, (240, 248, 247), outline=TEAL, width=4)
        ic(d, x0 + 295, y0 + 170, max(0.1, k)); ctext(d, (x0 + 295, y0 + 380), nm, F(44, True), PURPLE)
        for j, ln in enumerate(txt.split("\n")): ctext(d, (x0 + 295, y0 + 460 + j * 46), ln, F(32), (40, 40, 40))
    return "point"

YR_LAB = [1993, 1998, 2003, 2008, 2013, 2018]
def draw_chart(d, t, kind, stat, box, highs, hk, dim):
    names = STATS[stat]; vmax, step = SCALE[(kind, stat)]; X0, Y0, X1, Y1 = box
    xs = lambda y: X0 + (y - 1993) / 27 * (X1 - X0); ys = lambda v: Y1 - v / vmax * (Y1 - Y0)
    head = "Arbeitslosenquote (%)" if kind == "alq" else "BIP (Billionen US-$)"
    d.text((X0 - 60, Y0 - 62), head, font=F(30, True), fill=(60, 60, 60) if not dim else (180, 180, 180))
    if hk > 0:
        for (a, b) in highs: d.rectangle((xs(a), Y0, xs(b), Y1), fill=(255, 240, 150))
    v = 0.0; dec = 0 if step >= 1 else 1; k = 0
    while v <= vmax + 1e-9:
        y = ys(v); d.line([(X0, y), (X1, y)], fill=(215, 236, 234), width=2)
        if k % 2 == 0: d.text((X0 - 10, y), gde(v, dec), font=F(20), fill=(90, 90, 90), anchor="rm")
        v += step; k += 1
    for yr in YR_LAB: d.text((xs(yr), Y1 + 8), str(yr), font=F(20), fill=(90, 90, 90), anchor="mt")
    d.line([(X0, Y0), (X0, Y1), (X1, Y1)], fill=(60, 60, 60), width=3)
    if hk > 0:
        for (a, b) in highs:
            lab = str(int(round((a + b) / 2))) if b - a <= 1.01 else "%d–%d" % (round(a + 0.5), round(b - 0.5))
            d.text(((xs(a) + xs(b)) / 2, Y0 - 4), lab, font=F(20, True), fill=(180, 120, 0), anchor="mb")
    p = ease(t / 1.6) * 27
    for n in names:
        vals = D[kind][n]; c = COL[n] if not dim else tuple(int(x * 0.35 + 255 * 0.65) for x in COL[n])
        pts = [(xs(YEARS[i]), ys(vals[i])) for i in range(int(p) + 1)]; fr = p - int(p)
        if int(p) < 27 and fr > 0:
            i = int(p); pts.append((xs(YEARS[i]) + fr * (xs(YEARS[i + 1]) - xs(YEARS[i])), ys(vals[i] + fr * (vals[i + 1] - vals[i]))))
        if len(pts) > 1: d.line(pts, fill=c, width=4, joint="curve")
        for (x, y) in pts[:int(p) + 1]: d.ellipse((x - 5, y - 5, x + 5, y + 5), fill=c)
    return xs, ys

LBOX = (660, 240, 1170, 560); RBOX = (1340, 240, 1840, 560)
CHART_SC = {  # Statistik: [(These, Diagramm, Segment Vorlesen, Segment Zuordnung, Markierungen)]
 1: [(1, "alq", 1, 2, [(2014.5, 2020.5)]), (2, "bip", 3, 4, [(2008.5, 2009.5), (2010.5, 2011.5)])],
 2: [(3, "alq", 1, 2, [(2008.5, 2013.5)]), (4, "bip", 3, 4, [(2007.5, 2008.5), (2014.5, 2015.5)])],
 3: [(5, "alq", 1, 2, [(2011.5, 2012.5)]), (6, "bip", 3, 4, [(1992.6, 1993.5), (2019.5, 2020.4)])],
}
def make_chart_scene(stat):
    def f(d, t, st, en):
        d.text((BOARD[0] + 50, BOARD[1] + 22), "Statistik %d" % stat, font=F(44, True), fill=PURPLE)
        lx = BOARD[0] + 330
        for n in STATS[stat]:
            d.ellipse((lx, 88 - 12, lx + 24, 88 + 12), fill=COL[n]); d.text((lx + 32, 88), n, font=F(28, True), fill=(40, 40, 40), anchor="lm")
            lx += 32 + d.textlength(n, font=F(28, True)) + 40
        act = None
        for th in CHART_SC[stat]:
            if t >= st[th[2]][0] - 0.1: act = th
        boxes = {"alq": LBOX, "bip": RBOX}; res = {}
        assigned = act is not None and t >= st[act[3]][0] - 0.05
        for kind in ("alq", "bip"):
            hk = 1 if assigned and act[1] == kind else 0
            res[kind] = draw_chart(d, t, kind, stat, boxes[kind], act[4] if hk else [], hk, assigned and not hk)
        if act:
            thesis, kind, sg, sb, _ = act; ts = st[sb][0]; k = ease((t - st[sg][0]) / 0.35); y0 = 655 + (1 - k) * 60
            bx = boxes[kind]; ax = (bx[0] + bx[2]) / 2
            rr(d, (580, y0, 1820, y0 + 220), 20, (245, 240, 252), outline=PURPLE, width=4)
            if assigned:
                ka = ease((t - ts) / 0.3)
                d.polygon([(ax - 26, y0 + 2), (ax + 26, y0 + 2), (ax, y0 - 40 * ka)], fill=PURPLE)
                zu = "Diagramm Arbeitslosenquote" if kind == "alq" else "Diagramm BIP"
                d.text((615, y0 + 16), "These %d  →  gehört zu: %s" % (thesis, zu), font=F(30, True), fill=PURPLE)
            else:
                d.text((615, y0 + 16), "These %d  →  Zu welchem Diagramm gehört sie?" % thesis, font=F(30, True), fill=PURPLE)
                bob = math.sin(t * 6) * 6; d.ellipse((1660, y0 + 90 + bob, 1740, y0 + 170 + bob), fill=(255, 200, 40))
                ctext(d, (1700, y0 + 130 + bob), "?", F(54, True), "white")
            para(d, 615, y0 + 62, THESEN[thesis], F(29), (30, 30, 30), 1000, 38)
            if assigned and t > ts + 1.6:
                s = 1 + 0.5 * (1 - ease((t - ts - 1.6) / 0.25)); cx, cy = 1700, y0 + 130
                rr(d, (cx - 105 * s, cy - 40 * s, cx + 105 * s, cy + 40 * s), 16, GREEN)
                ctext(d, (cx, cy), "✓ stimmt", F(int(34 * s), True), "white")
            # lustige Kommentare
            xs, ys = res[kind]; kk = ease((t - ts - 2.6) / 0.25) if assigned else 0
            if thesis == 2: bubble(d, xs(2001), ys(3.4), "beste Freunde!", kk, size=26, tail=(10, 30))
            if thesis == 3: burst(d, 1270, 330, "AUTSCH!", ease((t - ts - 3.6) / 0.2) if assigned else 0)
            if thesis == 4: bubble(d, xs(2016), ys(0.6), "langsam, aber sicher", kk, size=22, tail=(10, 30))
            if thesis == 6: bubble(d, xs(2012), ys(1.4), "Aufholjagd! ↗", kk, (255, 240, 120), size=26, tail=(30, 40))
        return "point"
    return f

FREI = [("Käufer", lambda d, x, y, t: icon_shoe(d, x, y, 0.8), "mehr Auswahl, bessere Preise", "kleine Läden verschwinden"),
        ("Unternehmen", lambda d, x, y, t: icon_factory(d, x, y + 10, 0.6, t), "Kunden in der ganzen EU", "mehr Konkurrenz"),
        ("Beschäftigte", lambda d, x, y, t: icon_people(d, x, y + 10, 0.75), "neue Jobs durch Aufträge", "Jobverlust, Stellen woanders"),
        ("Lieferketten", lambda d, x, y, t: icon_bike(d, x, y + 10, 0.7), "Bremsen aus Italien zukaufen", "1 Lieferant fällt aus → Stillstand")]
def sc_frei(d, t, st, en):
    title(d, "Freihandel im Alltag: Chancen & Grenzen")
    slots = [st[0][0] + 0.3, st[1][0], st[1][0] + (st[1][1] - st[1][0]) * 0.4, st[2][0]]
    plus_d = [3.2, 1.0, 1.0, 1.0]; minus_d = [st[0][1] - st[0][0] - 3.5, 2.5, 2.2, 3.5]
    for i, (nm, ic, plus, minus) in enumerate(FREI):
        k = ease((t - slots[i]) / 0.35)
        if k <= 0: continue
        x0 = 590 + (i % 2) * 640; y0 = 150 + (i // 2) * 370 + (1 - k) * 40
        rr(d, (x0, y0, x0 + 610, y0 + 340), 24, (248, 248, 252), outline=PURPLE, width=4)
        ic(d, x0 + 95, y0 + 95, t); d.text((x0 + 190, y0 + 70), nm, font=F(40, True), fill=PURPLE)
        if t > slots[i] + plus_d[i] * 0 + 0.3:
            rr(d, (x0 + 25, y0 + 165, x0 + 585, y0 + 235), 16, (225, 245, 230)); d.text((x0 + 45, y0 + 200), "+  " + plus, font=F(28, True), fill=GREEN, anchor="lm")
        if t > slots[i] + max(1.0, minus_d[i]):
            rr(d, (x0 + 25, y0 + 250, x0 + 585, y0 + 320), 16, (250, 228, 228)); d.text((x0 + 45, y0 + 285), "–  " + minus, font=F(28, True), fill=RED, anchor="lm")
    if t > st[2][0] + 4.5:
        burst(d, 1755, 600, "STOPP!", ease((t - st[2][0] - 4.5) / 0.2), sc=0.75)
    return "point"

def face(d, cx, cy, r, happy):
    d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(255, 210, 60), outline=(60, 60, 60), width=4)
    for s in (-1, 1): d.ellipse((cx + s * r * 0.35 - 7, cy - r * 0.3 - 9, cx + s * r * 0.35 + 7, cy - r * 0.3 + 9), fill=(40, 40, 40))
    if happy: d.arc((cx - r * 0.55, cy - r * 0.35, cx + r * 0.55, cy + r * 0.55), 20, 160, fill=(40, 40, 40), width=6)
    else: d.arc((cx - r * 0.5, cy + r * 0.2, cx + r * 0.5, cy + r * 0.9), 200, 340, fill=(40, 40, 40), width=6)
def sc_fazit(d, t, st, en):
    title(d, "Fazit")
    ctext(d, (1210, 220), "dasselbe billige Paar Schuhe …", F(36, True), (60, 60, 60))
    icon_shoe(d, 1210, 340 + math.sin(t * 5) * 6, 2.0)
    dur = st[0][1] - st[0][0]
    for i, (lab, txt, c, bg, hp) in enumerate([("Käufer", "spart Geld", GREEN, (235, 248, 238), True),
                                                ("Nachbarbetrieb", "Jobs in Gefahr", RED, (252, 236, 236), False)]):
        k = ease((t - st[0][0] - dur * (0.3 + 0.25 * i)) / 0.35)
        if k <= 0: continue
        x0 = 620 + i * 640
        rr(d, (x0, 460, x0 + 540, 680), 22, bg, outline=c, width=5)
        face(d, x0 + 100, 570, 60 * k, hp); d.text((x0 + 190, 535), lab, font=F(36, True), fill=c, anchor="lm"); d.text((x0 + 190, 600), txt, font=F(32), fill=(30, 30, 30), anchor="lm")
    if t > st[0][0] + dur * 0.78:
        k = ease((t - st[0][0] - dur * 0.78) / 0.3)
        rr(d, (690, 730, 1730, 840), 30, PURPLE); ctext(d, (1210, 785), "Freihandel hat Gewinner und Verlierer.", F(int(40 * (0.8 + 0.2 * k)), True), "white")
    return "point"
def sc_outro(d, t, st, en):
    ctext(d, (1200, 300), "Danke fürs Zuschauen!", F(76, True), PURPLE)
    for k in range(12):
        ang = -math.pi / 2 + k * math.pi / 6 + t * 0.5; star(d, 1200 + 360 * math.cos(ang), 300 + 190 * math.sin(ang), 18, (255, 204, 0))
    icon_shoe(d, 1200, 560 - abs(math.sin(t * 5)) * 40, 1.4)
    for i, s in enumerate(["Quellen: teacheconomy.de (Joachim Herz Stiftung) – interaktive Statistik „EU-Binnenmarkt“,",
                           "Erklärfilm „Freihandel“; Europäische Kommission – Der Binnenmarkt.",
                           "Werte aus den Diagrammen abgelesen (Näherungswerte)."]):
        ctext(d, (1200, 720 + i * 42), s, F(26), (90, 90, 90))
    return "wave"

SCENES = {"intro": sc_intro, "method": sc_method, "frei": sc_frei, "fazit": sc_fazit, "outro": sc_outro,
          "s1": make_chart_scene(1), "s2": make_chart_scene(2), "s3": make_chart_scene(3)}

# ---------------- Zeitachse ----------------
def scene_table(times, total):
    order = []
    for i, (sc, _, _) in enumerate(SEGS):
        if not order or order[-1][0] != sc: order.append([sc, []])
        order[-1][1].append(i)
    tab = []
    for j, (sc, idx) in enumerate(order):
        tab.append([sc, 0.0 if j == 0 else times[idx[0]][0] - SCENE_PAD * 0.7, None, idx])
    for j in range(len(tab)): tab[j][2] = tab[j + 1][1] if j + 1 < len(tab) else total
    return tab

def chunks_for(text):
    parts = [p for p in re.split(r"(?<=[.!?:])\s+", text) if p]; out = []
    for p in parts:
        if out and len(out[-1]) + len(p) < 70: out[-1] += " " + p
        else: out.append(p)
    return out
def subtitle(d, t, times):
    for i, (a, b) in enumerate(times):
        if a - 0.1 <= t <= b + 0.2:
            ch = chunks_for(SEGS[i][1]); tot = sum(len(c) for c in ch); acc = 0; cur = ch[-1]
            for c in ch:
                acc += len(c)
                if t <= a + (b - a) * acc / tot: cur = c; break
            f = F(34, True); lines = wrap(d, cur, f, 1700); hh = 26 + 46 * len(lines)
            rr(d, (90, 1062 - hh, 1830, 1062), 20, (20, 20, 40))
            for k, ln in enumerate(lines): ctext(d, (960, 1062 - hh + 13 + 23 + 46 * k), ln, f, "white")
            return i
    return None

def render_frame(f, ctx):
    global BG
    times, tab, env = ctx; t = f / FPS
    if BG is None: BG = make_bg()
    im = BG.copy(); d = ImageDraw.Draw(im); clouds(d, t)
    mode = "idle"
    for sc, a, b, idx in tab:
        if a <= t < b or (sc == tab[-1][0] and t >= a):
            lt = t - a
            st = [(times[i][0] - a, times[i][1] - a) for i in idx]
            if lt < 0.3 and a > 0:  # Tafel schiebt sich rein
                off = int((1 - ease(lt / 0.3)) * 1400)
                layer = Image.new("RGB", (W, H), (255, 255, 255)); ld = ImageDraw.Draw(layer)
                mode = SCENES[sc](ld, lt, st, b - a) or "idle"
                box = (BOARD[0] + 8, BOARD[1] + 8, BOARD[2] - 8, BOARD[3] - 8)
                rr(d, BOARD, 28, (255, 255, 255), outline=PURPLE, width=6)
                crop = layer.crop(box)
                cw = box[2] - box[0] - off
                if cw > 0: im.paste(crop.crop((0, 0, cw, crop.size[1])), (box[0] + off, box[1]))
                d = ImageDraw.Draw(im)
            else:
                rr(d, BOARD, 28, (255, 255, 255), outline=PURPLE, width=6)
                mode = SCENES[sc](d, lt, st, b - a) or "idle"
            rr(d, BOARD, 28, None, outline=PURPLE, width=6)
            break
    si = subtitle(d, t, times)
    expr = SEGS[si][2] if si is not None else ("happy" if t > times[-1][1] else "normal")
    character(d, t, float(env[f]) if f < len(env) else 0, mode, expr)
    subtitle(d, t, times)
    return im

def worker(args):
    a, b, part, ctx = args
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "%dx%d" % (W, H), "-r", str(FPS),
           "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", part]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for f in range(a, b): p.stdin.write(render_frame(f, ctx).tobytes())
    p.stdin.close(); p.wait(); return part

if __name__ == "__main__":
    times, total, env = build_audio(); tab = scene_table(times, total); n = int(total * FPS)
    print("Dauer %.1fs, %d Frames" % (total, n))
    if len(sys.argv) > 1 and sys.argv[1] == "preview":
        ctx = (times, tab, env)
        for sc, a, b, idx in tab:
            for q in (0.15, 0.55, 0.95):
                render_frame(int((a + (b - a) * q) * FPS), ctx).save(os.path.join(WORK, "prev_%s_%d.png" % (sc, int(q * 100))))
        sys.exit()
    music(total)
    nparts = 8; step = (n + nparts - 1) // nparts
    jobs = [(i * step, min(n, (i + 1) * step), os.path.join(WORK, "part%d.mp4" % i), (times, tab, env)) for i in range(nparts)]
    with Pool(4) as pool: parts = pool.map(worker, jobs)
    with open(os.path.join(WORK, "list.txt"), "w") as fh:
        for p in parts: fh.write("file '%s'\n" % p)
    out = os.path.join(HERE, "Erklaerfilm_Freihandel_EU_Binnenmarkt.mp4")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", os.path.join(WORK, "list.txt"),
                    "-i", os.path.join(WORK, "voice.wav"), "-i", os.path.join(WORK, "music.wav"),
                    "-filter_complex", "[1:a]aresample=44100,volume=1.6[v];[2:a]aresample=44100,volume=0.12[m];[v][m]amix=inputs=2:duration=first:normalize=0[a]",
                    "-map", "0:v", "-map", "[a]", "-c:v", "copy", "-c:a", "aac", "-b:a", "160k", "-shortest", out], check=True)
    print("OK", out)
