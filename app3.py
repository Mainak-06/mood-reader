import re
import pickle
from pathlib import Path

import numpy as np
import streamlit as st
import streamlit.components.v1 as components

st.set_page_config(page_title="Mood Reader", page_icon="💬", layout="centered")

FOLDER = Path(__file__).parent

# emoji, main color, light page color, short message
EMOTIONS = {
    "sadness":  ("😢", "#3B6FD8", "#EAF1FF", "There's a heavy, low feeling in this text."),
    "joy":      ("😄", "#E8A200", "#FFF6DB", "This text sounds happy and upbeat."),
    "love":     ("🥰", "#DB3F77", "#FFE9F1", "There's warmth and affection in these words."),
    "anger":    ("😠", "#D63A2A", "#FFEAE6", "This text carries frustration or anger."),
    "fear":     ("😨", "#7A4FD0", "#F1EAFF", "There's worry or unease in these words."),
    "surprise": ("😲", "#0E9E99", "#E0F7F6", "This text sounds startled or amazed."),
}
NEUTRAL = ("💬", "#4F46E5", "#F1F3F9", "")

EXAMPLES = [
    ("😄", "I feel so happy and grateful today"),
    ("😢", "I feel lonely and empty without her"),
    ("😠", "I am furious about how they treated me"),
    ("😨", "I feel terrified about the exam tomorrow"),
    ("🥰", "I feel so loved and cared for by my family"),
    ("😲", "I am shocked and amazed by this news"),
]

# what floats around the page: (symbol, direction, how many, min secs, max secs)
PARTICLES = {
    "joy":      ("✨", "up",   18, 6, 11),
    "love":     ("💗", "up",   16, 7, 12),
    "anger":    ("🔥", "up",   18, 3, 6),
    "sadness":  ("💧", "down", 22, 3, 6),
    "fear":     ("🕸️", "down", 10, 9, 15),
    "surprise": ("🎊", "down", 20, 4, 8),
}


# a small message under each result
TIPS = {
    "joy": "Ride this wave. Share the good news with someone you like.",
    "sadness": "Be gentle with yourself. Talking to someone you trust can really help.",
    "love": "Tell that person how you feel. Small words can mean a lot.",
    "anger": "Take a slow breath before you reply or react.",
    "fear": "Name what worries you, then pick one small step to take.",
    "surprise": "Give yourself a moment to take it in before deciding anything.",
}


def get_style(label):
    return EMOTIONS.get(label, NEUTRAL)


# ---------------------------------------------------------------- loading

def read_file(name):
    path = FOLDER / name
    if not path.exists():
        raise FileNotFoundError(name)
    # the files might be saved with joblib or with plain pickle, so try both
    try:
        import joblib
        return joblib.load(path)
    except Exception:
        with open(path, "rb") as f:
            return pickle.load(f)


@st.cache_resource(show_spinner=False)
def load_everything():
    model = read_file("log_model.pkl")
    vectorizer = read_file("tfidf_vectorizer.pkl")
    emap = fix_map(read_file("emotion_map.pkl"))
    if {name_of(c, emap) for c in model.classes_} != set(EMOTIONS):
        raise ValueError("Emotion map does not match the model classes.")
    return model, vectorizer, emap


# NLTK English stopwords, bundled to avoid a network dependency on startup.
# https://github.com/nltk/nltk_data/blob/gh-pages/packages/corpora/stopwords.zip
STOPWORDS = frozenset("""
a about above after again against ain all am an and any
are aren aren't as at be because been before being below between
both but by can couldn couldn't d did didn didn't do does
doesn doesn't doing don don't down during each few for from further
had hadn hadn't has hasn hasn't have haven haven't having he he'd
he'll her here hers herself he's him himself his how i i'd
if i'll i'm in into is isn isn't it it'd it'll it's
its itself i've just ll m ma me mightn mightn't more most
mustn mustn't my myself needn needn't no nor not now o of
off on once only or other our ours ourselves out over own
re s same shan shan't she she'd she'll she's should shouldn shouldn't
should've so some such t than that that'll the their theirs them
themselves then there these they they'd they'll they're they've this those through
to too under until up ve very was wasn wasn't we we'd
we'll we're were weren weren't we've what when where which while who
whom why will with won won't wouldn wouldn't y you you'd you'll
your you're yours yourself yourselves you've
""".split())


def fix_map(raw):
    # we want {number: "name"}, but the file could be saved either way round
    if isinstance(raw, dict):
        if all(isinstance(v, (int, np.integer)) for v in raw.values()):
            return {int(v): str(k) for k, v in raw.items()}
        return {k: str(v) for k, v in raw.items()}
    if isinstance(raw, (list, tuple, np.ndarray)):
        return {i: str(v) for i, v in enumerate(raw)}
    raise ValueError("Invalid emotion map")


def name_of(cls, emap):
    for key in (cls, str(cls)):
        if key in emap:
            return str(emap[key]).lower()
    return str(cls).lower()


# ---------------------------------------------------------------- prediction

def clean(text, stop):
    # same cleaning as in the notebook: letters only, lowercase, no stopwords
    text = re.sub("[^a-zA-Z]", " ", text).lower()
    return " ".join(w for w in text.split() if w not in stop)


def predict(text, model, vectorizer, emap, stop):
    cleaned = clean(text, stop)
    if cleaned == "":
        return None

    X = vectorizer.transform([cleaned])
    probs = model.predict_proba(X)[0]

    ranked = []
    for cls, p in zip(model.classes_, probs):
        ranked.append((name_of(cls, emap), float(p)))
    ranked.sort(key=lambda x: x[1], reverse=True)

    # find the words that pushed the model toward the winner
    keywords = []
    try:
        best = int(np.argmax(probs))
        coefs = model.coef_[best] if model.coef_.shape[0] > 1 else model.coef_[0]
        words = vectorizer.get_feature_names_out()
        row = X.tocoo()
        scores = [(words[j], v * coefs[j]) for j, v in zip(row.col, row.data)]
        scores = [s for s in scores if s[1] > 0]
        scores.sort(key=lambda s: s[1], reverse=True)
        keywords = [w for w, _ in scores[:6]]
    except Exception:
        pass  # keywords are just a bonus, not important

    return {"ranked": ranked, "keywords": keywords}


def predict_sentences(text, model, vectorizer, emap, stop):
    parts = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]
    if len(parts) < 2:
        return []
    pairs = [(part, clean(part, stop)) for part in parts]
    pairs = [(part, cleaned) for part, cleaned in pairs if cleaned]
    if not pairs:
        return []
    matrix = vectorizer.transform([cleaned for _, cleaned in pairs])
    results = []
    for (part, _), probs in zip(pairs, model.predict_proba(matrix)):
        best = int(np.argmax(probs))
        results.append((part, name_of(model.classes_[best], emap), float(probs[best])))
    return results


# ---------------------------------------------------------------- look & feel

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,700&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

:root { --accent: __ACCENT__; --tint: __TINT__; --ink: #161822; --muted: #6A6F82; --line: #E3E6EF; }

html, body, [class*="css"], .stApp { font-family: 'Plus Jakarta Sans', system-ui, sans-serif; color: var(--ink); }
.stApp { background: var(--tint); transition: background .6s ease; }
header[data-testid="stHeader"], #MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"] { display: none !important; }
.block-container { max-width: 760px; padding-top: 3rem; padding-bottom: 4rem; position: relative; z-index: 1; }

.hero-title { font-family: 'Fraunces', Georgia, serif; font-weight: 700; font-size: clamp(2.3rem, 6vw, 3.4rem); line-height: 1.05; letter-spacing: -0.02em; margin: 0 0 .7rem 0; }
.hero-sub { color: var(--muted); font-size: 1.05rem; line-height: 1.6; max-width: 34rem; margin: 0 0 2rem 0; }

/* text box */
[data-testid="stTextArea"] label { display: none; }
[data-testid="stTextArea"] textarea {
  background: #fff !important; color: var(--ink) !important; caret-color: #000 !important;
  border: 1.5px solid var(--line) !important; border-radius: 18px !important; padding: 1.1rem 1.2rem !important;
  font-size: 1.05rem !important; line-height: 1.55 !important; font-family: 'Plus Jakarta Sans', sans-serif !important;
  box-shadow: 0 8px 30px rgba(22,24,34,.06); transition: border-color .2s, box-shadow .2s;
}
[data-testid="stTextArea"] textarea:focus { border-color: var(--accent) !important; box-shadow: 0 0 0 4px color-mix(in srgb, var(--accent) 18%, transparent) !important; }
[data-testid="stTextArea"] textarea::placeholder { color: #A3A8BA; }
[data-testid="stTextArea"] div[data-baseweb="textarea"], [data-testid="stTextArea"] div[data-baseweb="base-input"] { background: transparent !important; border: none !important; }

/* buttons */
.stButton > button {
  border-radius: 999px; font-weight: 600; font-family: 'Plus Jakarta Sans', sans-serif; transition: transform .15s, box-shadow .2s;
  border: 1.5px solid var(--line); background: #fff; color: var(--ink); padding: .45rem 1rem; font-size: .88rem; width: 100%;
}
.stButton > button:hover { border-color: var(--accent); color: var(--accent); transform: translateY(-1px); }
.stButton > button[kind="primary"] {
  background: var(--accent); color: #fff; border: none; font-size: 1.02rem; padding: .8rem 1.4rem;
  box-shadow: 0 10px 24px color-mix(in srgb, var(--accent) 35%, transparent);
}
.stButton > button[kind="primary"]:hover { color: #fff; transform: translateY(-2px); }
.stButton > button[kind="primary"] p, .stButton > button[kind="primary"] span { color: #fff !important; }

.hint { color: var(--muted); font-size: .85rem; margin: 1.1rem 0 .5rem 0; font-weight: 500; }

/* result card */
.result-card { background: #fff; border-radius: 24px; padding: 2rem 2rem 1.6rem 2rem; margin-top: 2rem; box-shadow: 0 20px 50px rgba(22,24,34,.08); border: 1px solid var(--line); animation: rise .55s cubic-bezier(.2,.8,.2,1); }
@keyframes rise { from { opacity: 0; transform: translateY(14px); } to { opacity: 1; transform: none; } }
.result-top { display: flex; align-items: center; gap: 1.2rem; }
.result-emoji { font-size: 3.6rem; line-height: 1; width: 5.2rem; height: 5.2rem; display: flex; align-items: center; justify-content: center; border-radius: 22px; background: var(--tint); flex-shrink: 0; transform-origin: center bottom; }
.result-label { font-family: 'Fraunces', Georgia, serif; font-size: 2.4rem; font-weight: 700; text-transform: capitalize; line-height: 1.05; color: var(--accent); margin: 0; }
.result-blurb { color: var(--muted); margin: .3rem 0 0 0; font-size: .98rem; }
.result-conf { margin-left: auto; text-align: right; flex-shrink: 0; }
.result-conf b { font-family: 'Fraunces', Georgia, serif; font-size: 2rem; display: block; line-height: 1; }
.result-conf span { color: var(--muted); font-size: .8rem; }

.bars { margin-top: 1.8rem; display: grid; gap: .7rem; }
.bar-row { display: grid; grid-template-columns: 6.2rem 1fr 3rem; align-items: center; gap: .8rem; font-size: .9rem; }
.bar-name { text-transform: capitalize; font-weight: 600; }
.bar-track { height: 10px; background: #EEF0F6; border-radius: 99px; overflow: hidden; }
.bar-fill { height: 100%; border-radius: 99px; width: 0; animation: grow .9s cubic-bezier(.2,.8,.2,1) forwards; }
@keyframes grow { to { width: var(--w); } }
.bar-pct { text-align: right; color: var(--muted); font-variant-numeric: tabular-nums; }

.kw-title { margin: 1.7rem 0 .6rem 0; font-size: .85rem; color: var(--muted); font-weight: 600; }
.kw { display: inline-block; padding: .3rem .8rem; margin: 0 .4rem .4rem 0; border-radius: 999px; background: var(--tint); color: var(--accent); font-weight: 600; font-size: .85rem; }

/* emoji animations, one per emotion */
.emo-joy { animation: joyBounce 1s ease-in-out infinite; }
.emo-sadness { animation: sadSway 3.2s ease-in-out infinite; }
.emo-love { animation: heartbeat 1.1s ease-in-out infinite; }
.emo-anger { animation: angryShake .45s ease-in-out infinite; }
.emo-fear { animation: tremble .18s linear infinite; }
.emo-surprise { animation: popIn .7s cubic-bezier(.2,1.6,.4,1) 1, wiggle 2.4s ease-in-out .8s infinite; }
@keyframes joyBounce { 0%,100% { transform: translateY(0) scale(1,1); } 40%,60% { transform: translateY(-14px) scale(.96,1.06); } 90% { transform: translateY(0) scale(1.08,.92); } }
@keyframes sadSway { 0%,100% { transform: rotate(-6deg) translateY(0); } 50% { transform: rotate(6deg) translateY(5px); } }
@keyframes heartbeat { 0%,100% { transform: scale(1); } 15% { transform: scale(1.2); } 30% { transform: scale(1); } 45% { transform: scale(1.14); } }
@keyframes angryShake { 0%,100% { transform: translateX(0) rotate(0); } 25% { transform: translateX(-5px) rotate(-4deg); } 75% { transform: translateX(5px) rotate(4deg); } }
@keyframes tremble { 0% { transform: translate(1px,0); } 25% { transform: translate(-1px,1px); } 50% { transform: translate(1px,-1px); } 75% { transform: translate(-1px,0); } 100% { transform: translate(1px,1px); } }
@keyframes popIn { 0% { transform: scale(.3); } 100% { transform: scale(1); } }
@keyframes wiggle { 0%,100% { transform: rotate(0) scale(1); } 20% { transform: rotate(-8deg) scale(1.1); } 40% { transform: rotate(8deg) scale(1.1); } 60% { transform: rotate(0) scale(1); } }

/* floating stuff in the background */
.fx { position: fixed; inset: 0; overflow: hidden; pointer-events: none; z-index: 0; }
.fx span { position: absolute; opacity: 0; animation-timing-function: linear; animation-iteration-count: infinite; }
.fx.up span { bottom: -10vh; animation-name: floatUp; }
.fx.down span { top: -10vh; animation-name: fallDown; }
@keyframes floatUp { 0% { transform: translateY(0) rotate(0deg); opacity: 0; } 12% { opacity: .65; } 85% { opacity: .5; } 100% { transform: translateY(-115vh) rotate(25deg); opacity: 0; } }
@keyframes fallDown { 0% { transform: translateY(0) rotate(0deg); opacity: 0; } 10% { opacity: .6; } 90% { opacity: .5; } 100% { transform: translateY(115vh) rotate(-20deg); opacity: 0; } }

/* extra features */
.mixed { margin-top: 1.5rem; padding: .8rem 1rem; border-radius: 14px; background: var(--tint); color: var(--ink); font-size: .92rem; }
.tip { margin-top: 1.4rem; padding-top: 1.1rem; border-top: 1px dashed var(--line); color: var(--muted); font-size: .95rem; line-height: 1.55; }
.tip b { color: var(--accent); }
.section-title { margin: 2.2rem 0 .6rem 0; font-weight: 700; font-size: 1rem; }
.sent-row { display: flex; align-items: center; gap: .8rem; padding: .7rem 1rem; background: #fff; border: 1px solid var(--line); border-radius: 14px; margin-bottom: .5rem; font-size: .92rem; }
.sent-row .t { flex: 1; }
.sent-row .l { font-weight: 600; text-transform: capitalize; white-space: nowrap; }
.strip { display: flex; height: 12px; border-radius: 99px; overflow: hidden; background: #EEF0F6; margin-bottom: .5rem; }
.strip-legend { display: flex; flex-wrap: wrap; gap: .9rem; color: var(--muted); font-size: .82rem; margin-bottom: .4rem; }
.stDownloadButton > button {
  border-radius: 999px; font-weight: 600; font-family: 'Plus Jakarta Sans', sans-serif; border: 1.5px solid var(--line);
  background: #fff; color: var(--ink); padding: .45rem 1.2rem; font-size: .88rem; margin-top: .6rem;
}
.stDownloadButton > button:hover { border-color: var(--accent); color: var(--accent); }

/* history */
.hist-title { margin: 2.4rem 0 .6rem 0; font-weight: 700; font-size: 1rem; }
.hist-row { display: flex; align-items: center; gap: .8rem; padding: .7rem 1rem; background: rgba(255,255,255,.7); border: 1px solid var(--line); border-radius: 14px; margin-bottom: .5rem; font-size: .92rem; }
.hist-row .t { flex: 1; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.hist-row .l { font-weight: 600; text-transform: capitalize; }
.foot { text-align: center; color: var(--muted); font-size: .8rem; margin-top: 3rem; }

@media (max-width: 560px) {
  .result-top { flex-wrap: wrap; }
  .result-conf { margin-left: 0; text-align: left; }
  .bar-row { grid-template-columns: 5rem 1fr 2.6rem; }
}
@media (prefers-reduced-motion: reduce) { * { animation: none !important; transition: none !important; } .bar-fill { width: var(--w); } }
</style>
"""


def add_css(accent, tint):
    st.markdown(CSS.replace("__ACCENT__", accent).replace("__TINT__", tint), unsafe_allow_html=True)


def result_card(res):
    label, top_p = res["ranked"][0]
    emoji, color, tint, message = get_style(label)

    bars = ""
    for name, p in res["ranked"]:
        c = get_style(name)[1]
        bars += (
            f'<div class="bar-row"><span class="bar-name">{name}</span>'
            f'<div class="bar-track"><div class="bar-fill" style="--w:{p*100:.1f}%;background:{c}"></div></div>'
            f'<span class="bar-pct">{p*100:.0f}%</span></div>'
        )

    words = ""
    if res["keywords"]:
        chips = "".join(f'<span class="kw">{w}</span>' for w in res["keywords"])
        words = f'<div class="kw-title">Words that shaped this result</div>{chips}'

    # if the top two emotions are close, say so
    mixed = ""
    if len(res["ranked"]) > 1 and top_p - res["ranked"][1][1] < 0.15:
        second = res["ranked"][1][0]
        mixed = (f'<div class="mixed">Mixed feelings: this text sits between '
                 f'<b>{label}</b> and <b>{second}</b>.</div>')

    tip = ""
    if label in TIPS:
        tip = f'<div class="tip"><b>Tip:</b> {TIPS[label]}</div>'

    return (
        f'<div class="result-card">'
        f'<div class="result-top"><div class="result-emoji emo-{label}">{emoji}</div>'
        f'<div><p class="result-label">{label}</p><p class="result-blurb">{message}</p></div>'
        f'<div class="result-conf"><b>{top_p*100:.0f}%</b><span>confidence</span></div></div>'
        f'<div class="bars">{bars}</div>{mixed}{words}{tip}</div>'
    )


def particles(label):
    if label not in PARTICLES:
        return ""
    symbol, direction, count, fast, slow = PARTICLES[label]
    spans = ""
    for i in range(count):
        # spread them out with simple math instead of random, so it looks the same every run
        left = (i * 37 + 11) % 100
        size = 16 + (i * 7) % 20
        secs = fast + ((i * 13) % 10) / 10 * (slow - fast)
        delay = ((i * 17) % 10) / 10 * secs
        spans += (
            f'<span style="left:{left}%;font-size:{size}px;'
            f'animation-duration:{secs:.1f}s;animation-delay:-{delay:.1f}s">{symbol}</span>'
        )
    return f'<div class="fx {direction}">{spans}</div>'


def sentence_section(res):
    # only worth showing when the text has more than one sentence
    items = res.get("sentences", [])
    if len(items) < 2:
        return ""
    rows = ""
    for text, label, p in items:
        emoji, c, _, _ = get_style(label)
        safe = text.replace("<", "&lt;").replace(">", "&gt;")
        rows += (f'<div class="sent-row"><span>{emoji}</span><span class="t">{safe}</span>'
                 f'<span class="l" style="color:{c}">{label} · {p*100:.0f}%</span></div>')
    return f'<div class="section-title">Sentence by sentence</div>{rows}'


def mood_strip(history):
    # small colored bar showing the mix of the last checks
    if len(history) < 2:
        return ""
    counts = {}
    for _, label in history:
        counts[label] = counts.get(label, 0) + 1
    bar, legend = "", ""
    for label, n in counts.items():
        emoji, c, _, _ = get_style(label)
        bar += f'<div style="width:{n / len(history) * 100:.0f}%;background:{c}"></div>'
        legend += f'<span>{emoji} {label} {n}</span>'
    return f'<div class="strip">{bar}</div><div class="strip-legend">{legend}</div>'


def make_report(res):
    lines = ["Mood Reader result", "", "Text: " + res.get("text", ""), ""]
    for name, p in res["ranked"]:
        lines.append(f"{name}: {p*100:.1f}%")
    return "\n".join(lines)


# ---------------------------------------------------------------- sound
# all sounds are made with the browser's Web Audio API, so no mp3 files needed

SOUND = """
<style>
body { margin: 0; font-family: system-ui, sans-serif; background: transparent; }
button { cursor: pointer; border: 1.5px solid __ACCENT__; background: #fff; color: __ACCENT__;
  border-radius: 999px; padding: 7px 16px; font-weight: 600; font-size: 13px; transition: all .2s; }
button:hover { background: __ACCENT__; color: #fff; }
</style>
<button id="b">🔊 Replay sound</button>
<script>
// run number: __RUN__  (changes every time so the sound plays again)
const LABEL = "__LABEL__";
const AUTO = __AUTO__;
let ctx;

function audio() {
  if (!ctx) ctx = new (window.AudioContext || window.webkitAudioContext)();
  if (ctx.state === 'suspended') ctx.resume();
  return ctx;
}

function tone(freq, when, length, type, volume, endFreq) {
  const c = audio(), osc = c.createOscillator(), gain = c.createGain();
  const start = c.currentTime + when;
  osc.type = type || 'sine';
  osc.frequency.setValueAtTime(freq, start);
  if (endFreq) osc.frequency.exponentialRampToValueAtTime(endFreq, start + length);
  gain.gain.setValueAtTime(0.0001, start);
  gain.gain.exponentialRampToValueAtTime(volume, start + 0.02);
  gain.gain.exponentialRampToValueAtTime(0.0001, start + length);
  osc.connect(gain); gain.connect(c.destination);
  osc.start(start); osc.stop(start + length + 0.05);
}

function noise(when, length, volume, freq) {
  const c = audio(), size = Math.floor(c.sampleRate * length), start = c.currentTime + when;
  const buffer = c.createBuffer(1, size, c.sampleRate), data = buffer.getChannelData(0);
  for (let i = 0; i < size; i++) data[i] = Math.random() * 2 - 1;
  const src = c.createBufferSource(); src.buffer = buffer;
  const filter = c.createBiquadFilter(); filter.type = 'bandpass'; filter.frequency.value = freq;
  const gain = c.createGain();
  gain.gain.setValueAtTime(volume, start);
  gain.gain.exponentialRampToValueAtTime(0.0001, start + length);
  src.connect(filter); filter.connect(gain); gain.connect(c.destination);
  src.start(start);
}

const sounds = {
  joy() {
    [523.25, 659.25, 783.99, 1046.5].forEach((f, i) => tone(f, i * 0.12, 0.35, 'triangle', 0.22));
    tone(1318.5, 0.5, 0.6, 'sine', 0.15);
  },
  sadness() {
    [440, 392, 349.23, 293.66].forEach((f, i) => tone(f, i * 0.5, 1.4, 'sine', 0.2));
    tone(146.83, 1.5, 1.8, 'sine', 0.12);
  },
  love() {
    [659.25, 830.61, 987.77].forEach((f, i) => tone(f, i * 0.18, 1.6, 'sine', 0.15));
    [0, 0.28, 1.1, 1.38].forEach(t => tone(90, t, 0.2, 'sine', 0.35, 50));  // heartbeat
  },
  anger() {
    tone(110, 0, 0.5, 'sawtooth', 0.25, 55);
    tone(112, 0, 0.5, 'square', 0.1, 50);
    noise(0, 0.25, 0.3, 800);
    tone(110, 0.45, 0.7, 'sawtooth', 0.25, 45);
    noise(0.45, 0.3, 0.3, 600);
  },
  fear() {
    tone(220, 0, 2, 'sine', 0.14, 196);
    tone(233, 0, 2, 'sine', 0.14, 208);
    tone(55, 0, 2.2, 'sine', 0.25);
    tone(1760, 0.6, 1.4, 'triangle', 0.05, 1568);
  },
  surprise() {
    tone(400, 0, 0.2, 'square', 0.1, 1200);
    tone(784, 0.25, 0.15, 'triangle', 0.22);
    tone(1046.5, 0.4, 0.6, 'triangle', 0.22);
  }
};

function play() {
  try { (sounds[LABEL] || sounds.joy)(); } catch (e) {}
}

document.getElementById('b').onclick = play;
if (AUTO) play();
</script>
"""


def sound_player(label, run_number, autoplay, color):
    html = SOUND.replace("__ACCENT__", color).replace("__LABEL__", label)
    html = html.replace("__AUTO__", "true" if autoplay else "false")
    return html.replace("__RUN__", str(run_number))


# ---------------------------------------------------------------- session state

defaults = {"user_text": "", "result": None, "history": [], "run_id": 0, "autoplay": False}
for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


def use_example(text):
    st.session_state.result = None
    st.session_state.user_text = text


def clear_text():
    st.session_state.user_text = ""
    st.session_state.result = None


# page colors follow the last result
current = st.session_state.result
if current:
    _, color, tint, _ = get_style(current["ranked"][0][0])
else:
    _, color, tint, _ = NEUTRAL

add_css(color, tint)
if current:
    st.markdown(particles(current["ranked"][0][0]), unsafe_allow_html=True)

# ---------------------------------------------------------------- page

st.markdown(
    '<h1 class="hero-title">How does this<br>text feel?</h1>'
    '<p class="hero-sub">Paste a sentence, a message or a diary line. '
    'The model reads it and tells you the emotion behind the words.</p>',
    unsafe_allow_html=True,
)

st.text_area(
    "Your text",
    key="user_text",
    on_change=lambda: st.session_state.update(result=None),
    height=150,
    max_chars=600,
    placeholder="Example: I feel so relieved after hearing back from them…",
    label_visibility="collapsed",
)

col1, col2 = st.columns([3, 1])
with col1:
    detect = st.button("Detect emotion", type="primary", use_container_width=True)
with col2:
    st.button("Clear", on_click=clear_text, use_container_width=True)

st.markdown('<div class="hint">Or try an example</div>', unsafe_allow_html=True)
cols = st.columns(3)
for i, (emoji, sentence) in enumerate(EXAMPLES):
    with cols[i % 3]:
        st.button(f"{emoji}  {sentence[:26]}…", key=f"example{i}", on_click=use_example,
                  args=(sentence,), use_container_width=True)

sound_on = st.toggle("🔊 Sound effects", value=True, key="sound_on")

if detect:
    text = st.session_state.user_text.strip()
    if text == "":
        st.warning("Write a sentence first, then press Detect emotion.")
    else:
        with st.spinner("Reading the mood…"):
            try:
                model, vectorizer, emap = load_everything()
            except Exception:
                st.error("Unable to load the model. Check the three .pkl files beside app3.py and the installed package versions.")
                st.stop()
            stop = STOPWORDS
            res = predict(text, model, vectorizer, emap, stop)
        if res is None:
            st.warning("I couldn't find any usable words. Try a longer sentence.")
        else:
            res["text"] = text
            res["sentences"] = predict_sentences(text, model, vectorizer, emap, stop)
            st.session_state.result = res
            st.session_state.run_id += 1
            st.session_state.autoplay = True
            st.session_state.history.insert(0, (text, res["ranked"][0][0]))
            st.session_state.history = st.session_state.history[:5]
            st.rerun()

if st.session_state.result:
    st.markdown(result_card(st.session_state.result), unsafe_allow_html=True)

    if sound_on:
        label = st.session_state.result["ranked"][0][0]
        components.html(
            sound_player(label, st.session_state.run_id, st.session_state.autoplay, get_style(label)[1]),
            height=52,
        )
        # only play automatically once per result
        st.session_state.autoplay = False

if st.session_state.result:
    st.markdown(sentence_section(st.session_state.result), unsafe_allow_html=True)
    st.download_button(
        "⬇ Save result",
        data=make_report(st.session_state.result),
        file_name="mood_result.txt",
        mime="text/plain",
        on_click="ignore",
    )

if st.session_state.history:
    rows = ""
    for text, label in st.session_state.history:
        emoji, c, _, _ = get_style(label)
        safe = text.replace("<", "&lt;").replace(">", "&gt;")
        rows += (f'<div class="hist-row"><span>{emoji}</span><span class="t">{safe}</span>'
                 f'<span class="l" style="color:{c}">{label}</span></div>')
    st.markdown(
        f'<div class="hist-title">Recent checks</div>{mood_strip(st.session_state.history)}{rows}',
        unsafe_allow_html=True,
    )

st.markdown(
    '<div class="foot">TF-IDF + Logistic Regression · sadness, joy, love, anger, fear, surprise</div>',
    unsafe_allow_html=True,
)
