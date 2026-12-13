# """Kontrola bazy: 4 pliki w data/<osoba>, 1 w data_test/<osoba>, każdy 15 s, 16 kHz, mono."""
from pathlib import Path
import soundfile as sf

bad = 0
people = sorted(p.name for p in Path("data").glob("*") if p.is_dir())
for p in people:
    tr = sorted((Path("data") / p).glob("*.wav"))
    te = sorted((Path("data_test") / p).glob("*.wav"))
    problems = []
    if len(tr) != 4: problems.append(f"data={len(tr)}")
    if len(te) != 1: problems.append(f"data_test={len(te)}")
    for f in tr + te:
        i = sf.info(f)
        if abs(i.duration - 15) > 0.05 or i.samplerate != 16000 or i.channels != 1:
            problems.append(f"{f.name}: {i.duration:.1f}s {i.samplerate}Hz {i.channels}ch")
    if problems:
        bad += 1
        print("PROBLEM", p, problems)
print(f"Osób: {len(people)}, z problemami: {bad}")
