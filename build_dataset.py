"""
Buduje bazę głosów: dla każdej osoby z people.txt
  data/<Osoba>/<Osoba>_1..4.wav   (2 nagrania z filmu A + 2 z filmu B)
  data_test/<Osoba>/<Osoba>_test.wav  (1 nagranie z filmu C)
Każde nagranie: 15 s, mono, 16 kHz, WAV.

Uruchomienie:  python build_dataset.py
Wznawianie:    po przerwaniu po prostu uruchom ponownie (gotowe osoby są pomijane).
Ręczne linki:  sources_manual.json (patrz niżej) - dla osób z FAIL w report.csv.
"""
import csv
import json
import re
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import yt_dlp
from silero_vad import get_speech_timestamps, load_silero_vad
from speechbrain.inference.speaker import EncoderClassifier
from speechbrain.utils.fetching import LocalStrategy
from unidecode import unidecode
import random
import time

# ----------------------------- KONFIGURACJA -----------------------------
SR = 16000
DUR = 15                  # długość nagrania [s]
SUB = 3                   # podfragmenty do weryfikacji głosu [s]
STRIDE = 5                # co ile sekund próbujemy okno [s]
MAX_MIN = 20              # pobieramy tylko pierwsze N minut filmu
SPEECH_RATIO = 0.85       # min. udział mowy w oknie (VAD)
MEAN_THR = 0.40           # min. średnie podobieństwo głosu do referencji
MIN_THR = 0.25            # min. podobieństwo najgorszego 3-sek. fragmentu
CANDIDATES = 8            # ile filmów z różnych kanałów brać pod uwagę
MIN_LEN, MAX_LEN = 300, 5400   # długość filmu [s]

PEOPLE_FILE = "people.txt"
MANUAL_FILE = "sources_manual.json"
REPORT_FILE = "report.csv"
TMP = Path("tmp")
STATE = {"fails": 0}

PL = ["{} wywiad", "{} rozmowa", "{} podcast", "{} przemówienie", "{} gość", "{} opowiada"]
PL_SPORT = ["{} konferencja prasowa", "{} wywiad dla", "{} rozmowa", "{} podcast"]
EN = ["{} interview", "{} speech", "{} talks", "{} Q&A"]

# need: fragmenty (bez polskich znaków, małymi literami); wystarczy, że jeden jest w tytule
OVERRIDES = {
    # obcokrajowcy - oryginalne głosy, zapytania po angielsku
    "Adele": {"q": EN, "need": ["adele"]},
    "Arnold Schwarzenegger": {"q": EN, "need": ["schwarzeneg"]},
    "Barack Obama": {"q": EN, "need": ["obama"]},
    "Brad Pitt": {"q": EN, "need": ["pitt"]},
    "Emma Watson": {"q": EN, "need": ["watson"]},
    "Meryl Streep": {"q": EN, "need": ["streep"]},
    "Morgan Freeman": {"q": EN, "need": ["freeman"]},
    # lektor
    "Krystyna Czubówna": {"q": ["Krystyna Czubówna wywiad", "Czubówna rozmowa", "Czubówna podcast"],
                          "need": ["czubown"]},
    # pseudonimy
    "Mata": {"q": ["Mata raper wywiad", "Mata Matczak rozmowa", "Mata podcast"], "need": ["mata"]},
    "Sokół": {"q": ["Sokół raper wywiad", "Sokół Sosnowski rozmowa", "Sokół podcast"], "need": ["sokol"]},
    "O.S.T.R.": {"q": ["OSTR wywiad", "O.S.T.R. rozmowa", "Ostry raper podcast"], "need": ["ostr"]},
    "Tede": {"q": ["Tede raper wywiad", "Tede rozmowa", "Tede podcast"], "need": ["tede"]},
    "Doda": {"q": ["Doda wywiad", "Doda rozmowa", "Doda podcast"], "need": ["doda"]},
    "Żurnalista": {"q": ["Żurnalista wywiad", "Żurnalista rozmowa", "Żurnalista Kanał Zero"],
                   "need": ["zurnal"]},
    "Quebonafide": {"q": PL, "need": ["quebo"]},
    "Sanah": {"q": ["Sanah wywiad", "Sanah rozmowa", "Sanah podcast"], "need": ["sanah"]},
    "Taco Hemingway": {"q": PL, "need": ["taco", "hemingway"]},
    "Pezet": {"q": ["Pezet raper wywiad", "Pezet rozmowa", "Pezet podcast"], "need": ["pezet"]},
}
SPORT = {
    "Dariusz Szpakowski", "Mateusz Borek", "Tomasz Smokowski", "Przemysław Rudzki",
    "Andrzej Twarowski", "Włodzimierz Szaranowicz", "Przemysław Babiarz", "Jacek Laskowski",
    "Tomasz Swędrowski", "Wojciech Drzyzga", "Zbigniew Boniek", "Wojciech Szczęsny",
    "Jakub Błaszczykowski", "Kamil Stoch", "Adam Małysz", "Iga Świątek", "Marcin Gortat",
    "Mariusz Pudzianowski", "Robert Lewandowski",
}

# ------------------------------- MODELE ---------------------------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
vad = load_silero_vad()
enc = EncoderClassifier.from_hparams(
    source="speechbrain/spkrec-ecapa-voxceleb",
    savedir="models/ecapa",
    run_opts={"device": DEVICE},
    local_strategy=LocalStrategy.COPY,
)


# ------------------------------ NARZĘDZIA -------------------------------
def slugify(name):
    return re.sub(r"[^A-Za-z0-9]+", "_", unidecode(name)).strip("_")


def norm(s):
    return unidecode(s or "").lower()


def title_ok(name, title):
    t = norm(title)
    cfg = OVERRIDES.get(name)
    if cfg:
        return any(n in t for n in cfg["need"])
    words = name.replace("-", " ").split()
    stems = [norm(w)[: max(3, len(w) - 2)] for w in words]
    surname = stems[-1]
    if len(surname) >= 5:  # wyraźne nazwisko: wystarczy samo nazwisko
        return surname in t
    return all(s in t for s in stems)  # imię I nazwisko


def queries_for(name):
    if name in OVERRIDES:
        qs = OVERRIDES[name]["q"]
    elif name in SPORT:
        qs = PL_SPORT
    else:
        qs = PL
    return [q.format(name) if "{}" in q else q for q in qs]


def find_videos(name, need=CANDIDATES):
    chosen, channels = [], set()
    with yt_dlp.YoutubeDL({"quiet": True, "extract_flat": True}) as ydl:
        for q in queries_for(name):
            try:
                res = ydl.extract_info(f"ytsearch10:{q}", download=False)
            except Exception:
                continue
            for e in res.get("entries", []):
                ch = e.get("channel") or e.get("uploader")
                d = e.get("duration") or 0
                if ch in channels or not (MIN_LEN <= d <= MAX_LEN):
                    continue
                if not title_ok(name, e.get("title") or ""):
                    continue
                channels.add(ch)
                chosen.append(e["url"])
                if len(chosen) == need:
                    return chosen
    return chosen


def download(url, out):
    opts = {
        "quiet": False,
        "no_warnings": True,
        "format": "bestaudio[abr<=70]/worstaudio/bestaudio",
        "outtmpl": str(out) + ".%(ext)s",
        "concurrent_fragment_downloads": 4,
        "socket_timeout": 30,
        "retries": 3,
        "sleep_interval": 2,
        "max_sleep_interval": 6,
    }
    with yt_dlp.YoutubeDL(opts) as y:
        info = y.extract_info(url, download=True)
        raw = Path(y.prepare_filename(info))
    fixed = Path(str(out) + "_16k.wav")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw),
                    "-t", str(MAX_MIN * 60), "-ac", "1", "-ar", str(SR), str(fixed)],
                   check=True)
    wav, _ = sf.read(fixed, dtype="float32")
    return wav


def candidate_starts(wav):
    ts = get_speech_timestamps(torch.from_numpy(wav), vad, sampling_rate=SR,
                               min_silence_duration_ms=700)
    mask = np.zeros(len(wav), bool)
    for t in ts:
        mask[t["start"]:t["end"]] = True
    win = DUR * SR
    return [s for s in range(0, len(wav) - win, STRIDE * SR)
            if mask[s:s + win].mean() > SPEECH_RATIO]


def window_embs(wav, s):
    """5 embeddingów (po 3 s) dla okna zaczynającego się w próbce s."""
    chunks = np.stack([wav[s + i * SUB * SR: s + (i + 1) * SUB * SR] for i in range(DUR // SUB)])
    with torch.no_grad():
        e = enc.encode_batch(torch.from_numpy(chunks)).squeeze(1)
    e = torch.nn.functional.normalize(e, dim=1)
    return e.cpu().numpy()


def analyze(wav):
    starts = candidate_starts(wav)
    E = [window_embs(wav, s) for s in starts]
    M = np.array([e.mean(0) for e in E]) if E else np.zeros((0, 192))
    if len(M):
        M = M / np.linalg.norm(M, axis=1, keepdims=True)
    return starts, E, M


def common_voice(vids):
    """Głos wspólny dla wszystkich filmów = bohater (prowadzący zwykle się zmieniają)."""
    best, ref = -1.0, None
    for m in vids[0]["M"]:
        score = min(float((v["M"] @ m).max()) for v in vids[1:])
        if score > best:
            best, ref = score, m
    return ref, best

def refine(ref, vids):
    """Uśrednia głos z kilku najlepszych okien z każdego filmu - bardziej odporne na zmianę mikrofonu."""
    vecs = [ref]
    for v in vids:
        sims = v["M"] @ ref
        for i in np.argsort(sims)[-3:]:
            if sims[i] > 0.35:
                vecs.append(v["M"][i])
    r = np.mean(vecs, axis=0)
    return r / np.linalg.norm(r)

def pick(starts, E, ref, k):
    """k nienakładających się okien o najwyższym podobieństwie do referencji."""
    ok = []
    for s, e in zip(starts, E):
        sim = e @ ref
        if sim.mean() > MEAN_THR and (sim > MIN_THR).sum() >= 4:
            ok.append((float(sim.mean()), s))
    chosen = []
    for _, s in sorted(ok, reverse=True):
        if all(abs(s - c) >= DUR * SR for c in chosen):
            chosen.append(s)
        if len(chosen) == k:
            return chosen
    return None


# ------------------------------ GŁÓWNA LOGIKA ---------------------------
PLAN = [(2, "data"), (2, "data"), (1, "data_test")]      # (ile nagrań, folder) dla filmów 0,1,2


def process(name, log, manual):
    slug = slugify(name)
    forced = None
    if name in manual:
        m = manual[name]
        urls = [m[k]["url"] for k in ("A", "B", "test")]
        fs = [m[k].get("starts") for k in ("A", "B", "test")]
        if all(fs) and [len(f) for f in fs] == [2, 2, 1]:
            forced = fs
        need_ok = 3
    else:
        urls = find_videos(name)
        need_ok = 3
        if len(urls) < 3:
            log.writerow([name, "FAIL", f"tylko {len(urls)} źródeł"])
            return

    vids = []
    for i, u in enumerate(urls):
        try:
            wav = download(u, TMP / f"{slug}_{i}")
            STATE["fails"] = 0
        except Exception as e:
            print(f"  pominięto {u}: {e}")
            STATE["fails"] += 1
            continue
        if forced:
            vids.append({"url": u, "wav": wav})
        else:
            starts, E, M = analyze(wav)
            if len(starts) < 2:
                continue                         # za mało czystej mowy - następny film
            vids.append({"url": u, "wav": wav, "starts": starts, "E": E, "M": M})
        if len(vids) == need_ok:
            break
    if len(vids) < 3:
        log.writerow([name, "FAIL", f"tylko {len(vids)} użytecznych filmów"])
        return

    selections = []                              # (film, start_sample, folder)
    if forced:
        for vi, (k, folder) in enumerate(PLAN):
            for s in forced[vi]:
                selections.append((vi, int(s * SR), folder))
    else:
        ref, score = common_voice(vids)
        ref = refine(ref, vids)
        if ref is None or score < MEAN_THR:
            log.writerow([name, "FAIL", f"brak wspólnego głosu ({score:.2f})"])
            return
        for vi, (k, folder) in enumerate(PLAN):
            v = vids[vi]
            sel = pick(v["starts"], v["E"], ref, k)
            if sel is None:
                best = max(((e @ ref).mean() for e in v["E"]), default=0)
                log.writerow([name, "FAIL",
                              f"film {vi}: za mało pasujących okien (najlepsze {best:.2f}, kandydatów {len(v['starts'])})",
                              " | ".join(x["url"] for x in vids)])
                return
            selections += [(vi, s, folder) for s in sel]

    n = 1
    for vi, s, folder in selections:
        if folder == "data":
            dst = Path("data") / slug / f"{slug}_{n}.wav"
            n += 1
        else:
            dst = Path("data_test") / slug / f"{slug}_test.wav"
        dst.parent.mkdir(parents=True, exist_ok=True)
        sf.write(dst, vids[vi]["wav"][s:s + DUR * SR], SR, subtype="PCM_16")
        log.writerow([name, "OK", str(dst), vids[vi]["url"], round(s / SR, 1)])


def already_done(name):
    slug = slugify(name)
    return (len(list((Path("data") / slug).glob("*.wav"))) == 4
            and len(list((Path("data_test") / slug).glob("*.wav"))) == 1)


def main():
    TMP.mkdir(exist_ok=True)
    names = [l.strip() for l in open(PEOPLE_FILE, encoding="utf-8") if l.strip()]
    manual = json.load(open(MANUAL_FILE, encoding="utf-8")) if Path(MANUAL_FILE).exists() else {}
    new_report = not Path(REPORT_FILE).exists()
    with open(REPORT_FILE, "a", newline="", encoding="utf-8") as f:
        log = csv.writer(f)
        if new_report:
            log.writerow(["osoba", "status", "plik_lub_powod", "url", "start_s"])
        for i, name in enumerate(names, 1):
            if already_done(name):
                continue
            print(f"[{i}/{len(names)}] {name}")
            try:
                process(name, log, manual)
            except Exception as e:
                log.writerow([name, "ERROR", str(e)])
            f.flush()
            for p in TMP.glob("*"):
                p.unlink()
            if STATE["fails"] >= 6:
                print("Prawdopodobna blokada YouTube. Czekam 60 minut i próbuję dalej...", flush=True)
                time.sleep(60 * 60)
                STATE["fails"] = 0
            time.sleep(random.uniform(5, 15))

if __name__ == "__main__":
    main()
