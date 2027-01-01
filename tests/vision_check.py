#!/usr/bin/env python3
"""Does a server with images on (TEXT_ONLY=0) see them correctly? Draws its own pictures (stdlib only) with known content:
grids of coloured cells and of 3-digit numbers, square, wide and tall, and asks the model to read them row by row.
It finds a broken image path (encoder in fp16: 0 of 304 cells). It does not tell the position grid of Muse Glimmer 1.0 from
the one of 1.5: the model reads every cell with both, so that would need harder pictures or a real benchmark.

  TEXT_ONLY=0 launch/general.sh, then tests/vision_check.py [--rounds 2] [--save DIR]      (BASE = server, default :8030)
  the 1.0 grid, for comparison:  TEXT_ONLY=0 EXTRA_ENV=-e,MUSE_VISION_IJ=0 launch/general.sh

Quick checks come first: text, a long text, one plain picture. If one of them fails, the grids are skipped.
Exit code 1 if fewer than 95% of the cells in any shape are right, or if a text or two-picture request fails."""
import argparse
import base64
import json
import os
import random
import re
import struct
import sys
import time
import urllib.error
import urllib.request
import zlib
from concurrent.futures import ThreadPoolExecutor

BASE = os.environ.get("BASE", "http://127.0.0.1:8030").rstrip("/")
MODEL = os.environ.get("MODEL", "muse-glimmer-1.5-30b")
COLORS = {"red": (220, 30, 30), "green": (30, 160, 50), "blue": (30, 70, 220), "yellow": (250, 220, 30),
          "black": (20, 20, 20), "white": (250, 250, 250), "orange": (250, 140, 20), "purple": (130, 40, 170)}
FONT = {"0": "01110 10001 10011 10101 11001 10001 01110", "1": "00100 01100 00100 00100 00100 00100 01110",
        "2": "01110 10001 00001 00110 01000 10000 11111", "3": "11111 00010 00100 00010 00001 10001 01110",
        "4": "00010 00110 01010 10010 11111 00010 00010", "5": "11111 10000 11110 00001 00001 10001 01110",
        "6": "00110 01000 10000 11110 10001 10001 01110", "7": "11111 00001 00010 00100 01000 01000 01000",
        "8": "01110 10001 10001 01110 10001 10001 01110", "9": "01110 10001 10001 01111 00001 00010 01100"}


class Picture:
    def __init__(self, w, h, rgb=(200, 200, 200)):
        self.w, self.h, self.rows = w, h, [bytearray(bytes(rgb) * w) for _ in range(h)]

    def box(self, x, y, w, h, rgb):
        for r in self.rows[max(0, y):min(self.h, y + h)]:
            r[3 * x:3 * (x + w)] = bytes(rgb) * w

    def number(self, x, y, text, px, rgb=(0, 0, 0)):
        for i, ch in enumerate(text):
            for j, line in enumerate(FONT[ch].split()):
                for k, bit in enumerate(line):
                    if bit == "1":
                        self.box(x + (6 * i + k) * px, y + j * px, px, px, rgb)

    def png(self):
        part = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))  # noqa: E731
        raw = b"".join(b"\0" + bytes(r) for r in self.rows)
        return (b"\x89PNG\r\n\x1a\n" + part(b"IHDR", struct.pack(">IIBBBBB", self.w, self.h, 8, 2, 0, 0, 0))
                + part(b"IDAT", zlib.compress(raw, 6)) + part(b"IEND", b""))


def colors(rng, rows, cols, cell=200, gap=16):
    """No colour next to itself, so a shifted answer is always wrong."""
    p, grid = Picture(cols * cell, rows * cell), []
    for r in range(rows):
        grid.append([])
        for c in range(cols):
            near = {grid[r][c - 1] if c else None, grid[r - 1][c] if r else None}
            grid[r].append(rng.choice([x for x in COLORS if x not in near]))
            p.box(c * cell + gap, r * cell + gap, cell - 2 * gap, cell - 2 * gap, COLORS[grid[r][c]])
    return p, grid


def numbers(rng, rows, cols, cell=(200, 100), px=6):
    p = Picture(cols * cell[0], rows * cell[1], (255, 255, 255))
    grid = [[str(rng.randint(100, 999)) for _ in range(cols)] for _ in range(rows)]
    for r in range(rows):
        for c in range(cols):
            p.number(c * cell[0] + (cell[0] - 17 * px) // 2, r * cell[1] + (cell[1] - 7 * px) // 2, grid[r][c], px)
    return p, grid


def ask(content, max_tokens=3000):
    body = {"model": MODEL, "messages": [{"role": "user", "content": content}], "max_tokens": max_tokens, "temperature": 0,
            "chat_template_kwargs": {"reasoning_effort": "low"}}
    req = urllib.request.Request(BASE + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t = time.time()
    try:
        with urllib.request.urlopen(req, timeout=300) as f:
            d = json.load(f)
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"HTTP {e.code}: {e.read().decode(errors='replace')[:300]}") from None
    return d["choices"][0]["message"].get("content") or "", d["usage"]["prompt_tokens"], time.time() - t


def image(p):
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(p.png()).decode()}}


def read_grid(text):
    """The last JSON list of lists in the answer."""
    for m in reversed(list(re.finditer(r"\[\s*\[.*?\]\s*\]", text, re.S))):
        try:
            return [[str(x).strip().lower() for x in r] for r in json.loads(m.group())]
        except (ValueError, TypeError):
            continue
    return []


def run(case):
    kind, shape, rows, cols, seed, save = case
    p, grid = (colors if kind == "colours" else numbers)(random.Random(f"{kind}{shape}{seed}"), rows, cols)
    if save:
        with open(os.path.join(save, f"{kind}_{shape}_{seed}.png"), "wb") as f:
            f.write(p.png())
    what = (f"coloured squares on a grey background. Use only these names: {', '.join(COLORS)}" if kind == "colours"
            else "three-digit numbers")
    text, tokens, s = ask([image(p), {"type": "text", "text": f"The picture shows a grid of {what}. Read it row by row from top to "
                           "bottom, each row from left to right. Answer only with a JSON list of rows, each row a list of strings."}])
    got = read_grid(text)
    ok = sum(r < len(got) and c < len(got[r]) and got[r][c] == grid[r][c] for r in range(rows) for c in range(cols))
    return dict(kind=kind, shape=shape, size=f"{p.w}x{p.h}", ok=ok, n=rows * cols, tokens=tokens, s=s, want=grid, got=got or text[:80])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--save", help="also write the pictures here")
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.save:
        os.makedirs(a.save, exist_ok=True)
    shapes = {"colours": {"square": (4, 4), "wide": (2, 8), "tall": (8, 2)},
              "numbers": {"square": (8, 4), "wide": (4, 10), "tall": (16, 2)}}
    cases = [(k, s, *rc, i, a.save) for i in range(a.rounds) for k, v in shapes.items() for s, rc in v.items()]
    plain = Picture(300, 200)
    plain.box(50, 50, 200, 100, COLORS["red"])
    lines = [f"Line {i}: the crate holds {i * 7 % 90 + 10} screws." for i in range(400)]
    lines[250] = "Line 250: the secret word is LANTERN."
    quick = (("text without a picture", "What is 17 * 23? Answer with the number only.", "391"),
             ("long text without a picture", "\n".join(lines) + "\nWhat is the secret word? Answer with one word.", "lantern"),
             ("one plain picture", [image(plain), {"type": "text", "text": "Which colour is the box? Answer with one word."}], "red"))
    failed = 0
    for name, content, want in quick:
        t, tokens, _ = ask(content, 400)
        ok = want in t.lower()
        failed += not ok
        print(f"{name} ({tokens} prompt tokens):", "ok" if ok else f"WRONG: {t[:80]!r}", flush=True)
    if failed:
        print("FAIL (grids skipped)")
        sys.exit(1)
    with ThreadPoolExecutor(2) as ex:
        res = list(ex.map(run, cases))
    bad = 0
    for r in res:
        print(f"{r['kind']:8s} {r['shape']:6s} {r['size']:>9s}  {r['ok']:2d}/{r['n']} cells right  {r['tokens']} prompt tokens  {r['s']:.1f} s")
        if r["ok"] < r["n"]:
            print(f"    shown: {r['want']}\n    read:  {r['got']}")
    for s in ("square", "wide", "tall"):
        ok, n = (sum(r[x] for r in res if r["shape"] == s) for x in ("ok", "n"))
        bad += ok < 0.95 * n
        print(f"{s:6s}: {ok}/{n} = {100 * ok / n:.0f}%")
    one, two = Picture(300, 200), Picture(300, 200)
    one.box(50, 50, 200, 100, COLORS["red"]), two.box(50, 50, 200, 100, COLORS["blue"])
    t = ask([image(one), image(two), {"type": "text", "text": "Which colour is the box in the first picture, and which in the second? "
             "Answer with two words: first, second."}], 400)[0].lower()
    ok = 0 <= t.find("red") < t.find("blue")
    print("two pictures in one request:", "ok" if ok else f"WRONG: {t[:80]!r}")
    bad += not ok
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)
    print("PASS" if not bad else "FAIL")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
