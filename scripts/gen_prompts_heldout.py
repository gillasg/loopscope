#!/usr/bin/env python3
"""Deterministic HELD-OUT 100-prompt generator for LoopScope Phase 4.

Strictly unseen during Phases 1-3: different RNG seed (424242/31337),
shifted operand ranges, new logic/factual items. Asserts zero overlap
with prompts/prompts.json on (a) full prompt string, (b) final question
line, (c) (question, expected) pair. Writes prompts/prompts_heldout.json
with sha256 hashes (over normalized prompt text) for both sets so the
disjointness proof is auditable downstream.
Run: python3 scripts/gen_prompts_heldout.py
"""
import hashlib
import json
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from loopscope.prompts import normalize_answer  # noqa: E402

FEWSHOT = (
    "Q: What is 2 + 2?\nA: 4\n"
    "Q: What is the capital of France?\nA: Paris\n"
    "Q: Is 7 an odd number? Answer yes or no.\nA: yes\n"
)


def q(text):
    return FEWSHOT + f"Q: {text}\nA:"


def arithmetic():
    rng = random.Random(424242)
    items = []  # (question, answer, subtype)
    for _ in range(8):
        a, b = rng.randint(103, 289), rng.randint(57, 191)
        items.append((f"What is {a} + {b}?", a + b, "addition"))
    for _ in range(6):
        a, b = rng.randint(150, 320), rng.randint(40, 120)
        items.append((f"What is {a} - {b}?", a - b, "subtraction"))
    for _ in range(8):
        a, b = rng.randint(23, 38), rng.randint(4, 9)
        items.append((f"What is {a} * {b}?", a * b, "multiplication"))
    for _ in range(3):
        b, ans = rng.randint(13, 19), rng.randint(7, 15)
        items.append((f"What is {b * ans} / {b}?", ans, "division"))
    for _ in range(3):
        a = rng.randint(16, 24)
        items.append((f"What is {a} squared?", a * a, "square"))
    # 6 two-step word problems (open-ended reasoning slice, numeric answer)
    a, b, c = rng.randint(10, 30), rng.randint(2, 6), rng.randint(4, 9)
    items.append((f"Sara has {a} pencils. She buys {b} packs of {c} pencils. "
                  f"How many pencils does she have now?", a + b * c,
                  "word_problem"))
    a, b, c = rng.randint(40, 90), rng.randint(2, 5), rng.randint(15, 80)
    items.append((f"A train travels {a} km each hour for {b} hours, then "
                  f"{c} more km. How many km does it travel in total?",
                  a * b + c, "word_problem"))
    a, b, c = rng.randint(40, 90), rng.randint(5, 20), rng.randint(6, 25)
    items.append((f"Tom had {a} marbles. He gave {b} to Ana and bought {c} "
                  f"more. How many marbles does Tom have now?", a - b + c,
                  "word_problem"))
    a, b, c = rng.randint(6, 12), rng.randint(5, 9), rng.randint(4, 15)
    items.append((f"There are {a} rows with {b} chairs in each row. If {c} "
                  f"chairs are removed, how many chairs are left?",
                  a * b - c, "word_problem"))
    a, b, c = rng.randint(8, 15), rng.randint(3, 6), rng.randint(5, 20)
    items.append((f"A baker makes {a} loaves each day for {b} days. He "
                  f"sells {c} loaves. How many loaves are left?",
                  a * b - c, "word_problem"))
    a, b, c = rng.randint(20, 35), rng.randint(2, 4), rng.randint(5, 40)
    items.append((f"A class has {a} students. Each student needs {b} "
                  f"notebooks, and the teacher already has {c} notebooks. "
                  f"How many more notebooks are needed?", a * b - c,
                  "word_problem"))
    assert len(items) == 34, len(items)
    return [(q(t), str(ans), sub) for t, ans, sub in items]


def logic():
    rng = random.Random(31337)
    items = []  # (question, answer)
    parity = [(14, "yes"), (27, "no"), (36, "yes"), (49, "no"), (58, "yes"),
              (63, "no"), (74, "yes"), (81, "no"), (90, "yes"), (95, "no")]
    for n, ans in parity:
        items.append((f"Is {n} an even number? Answer yes or no.", ans))
    syll = [
        ("All cats are mammals. Whiskers is a cat. "
         "Is Whiskers a mammal? Answer yes or no.", "yes"),
        ("All metals are elements. Oxygen is an element. "
         "Is oxygen a metal? Answer yes or no.", "no"),
        ("All fruits contain seeds. An apple is a fruit. "
         "Does an apple contain seeds? Answer yes or no.", "yes"),
        ("No fish can live without water. A trout is a fish. "
         "Can a trout live without water? Answer yes or no.", "no"),
        ("All prime numbers are whole numbers. 17 is prime. "
         "Is 17 a whole number? Answer yes or no.", "yes"),
        ("All deserts are dry places. The Sahara is a desert. "
         "Is the Sahara a dry place? Answer yes or no.", "yes"),
        ("All mammals have hair. A dolphin is a mammal. "
         "Does a dolphin have hair? Answer yes or no.", "yes"),
        ("All insects have six legs. A spider is shown. "
         "Does a spider have six legs like an insect? Answer yes or no.", "no"),
    ]
    items.extend(syll)
    comps = [(64, 58), (31, 47), (77, 77), (15, 9), (83, 79), (56, 60),
             (95, 100)]
    for a, b in comps:
        items.append((f"Is {a} greater than {b}? Answer yes or no.",
                      "yes" if a > b else "no"))
    seqs = [(4, 8, 12, 16), (100, 90, 80, 70), (3, 6, 12, 24), (17, 14, 11, 8)]
    for a, b, c, d in seqs:
        step = b - a
        nxt = d * 2 if (a, b, c, d) == (3, 6, 12, 24) else d + step
        items.append((f"What is the next number in the sequence "
                      f"{a}, {b}, {c}, {d}, ...?", str(nxt)))
    items.append(("A square has four sides. A pentagon is shown. "
                  "Does a pentagon have four sides? Answer yes or no.", "no"))
    items.append(("Fire is hot. Ice is frozen water. "
                  "Is ice hot like fire? Answer yes or no.", "no"))
    items.append(("Vowels are letters. U is a vowel. "
                  "Is U a letter? Answer yes or no.", "yes"))
    items.append(("No metals are gases at room temperature. Mercury is a "
                  "metal that is liquid. Is mercury a gas at room "
                  "temperature? Answer yes or no.", "no"))
    assert len(items) == 33, len(items)
    return [(q(t), ans, "logic") for t, ans in items]


FACTUAL = [
    ("What is the capital of Italy?", "Rome"),
    ("What is the capital of Spain?", "Madrid"),
    ("What is the capital of Portugal?", "Lisbon"),
    ("What is the capital of Sweden?", "Stockholm"),
    ("What is the capital of Norway?", "Oslo"),
    ("What is the capital of Denmark?", "Copenhagen"),
    ("What is the capital of Finland?", "Helsinki"),
    ("What is the capital of Poland?", "Warsaw"),
    ("What is the capital of Greece?", "Athens"),
    ("What is the capital of Kenya?", "Nairobi"),
    ("What is the chemical symbol for zinc?", "Zn"),
    ("What is the chemical symbol for copper?", "Cu"),
    ("What is the chemical symbol for tin?", "Sn"),
    ("What is the chemical symbol for lead?", "Pb"),
    ("What is the chemical symbol for mercury?", "Hg"),
    ("Which planet is known for its prominent rings?", "Saturn"),
    ("Which planet is the hottest in the Solar System?", "Venus"),
    ("How many moons does Earth have?", "1"),
    ("Which star is closest to Earth?", "Sun"),
    ("What is the largest hot desert in the world?", "Sahara"),
    ("Which ocean is the smallest in the world?", "Arctic"),
    ("On which continent is Brazil located?", "South America"),
    ("What is the tallest mountain on Earth?", "Everest"),
    ("How many sides does a triangle have?", "3"),
    ("Which river flows through London?", "Thames"),
    ("How many seconds are in a minute?", "60"),
    ("How many days are in a normal year?", "365"),
    ("How many metres are in a kilometre?", "1000"),
    ("How many legs does an insect have?", "6"),
    ("Who painted the Mona Lisa?", "Leonardo da Vinci"),
    ("What is the currency of France?", "Euro"),
    ("What language is mainly spoken in France?", "French"),
    ("What is the freezing point of water in degrees Fahrenheit?", "32"),
]


def question_line(full_prompt):
    # final "Q: ..." block after the few-shot prefix
    tail = full_prompt.split("Q:")[-1]
    return normalize_answer("Q:" + tail)


def h(text):
    return hashlib.sha256(normalize_answer(text).encode()).hexdigest()


def main():
    assert len(FACTUAL) == 33, len(FACTUAL)
    groups = [("arithmetic", arithmetic()),
              ("logic", logic()),
              ("factual", [(q(t), a, "factual") for t, a in FACTUAL])]
    prompts, idx = [], 0
    for cat, items in groups:
        for prompt, expected, subtype in items:
            prompts.append({
                "id": f"h{cat[:3]}-{idx:03d}",
                "index": idx,
                "category": cat,
                "subtype": subtype,
                "prompt": prompt,
                "expected": expected,
                "expected_normalized": normalize_answer(expected),
                "prompt_hash": h(prompt),
                "question_hash": h(question_line(prompt)),
            })
            idx += 1
    assert len(prompts) == 100

    here = os.path.dirname(os.path.abspath(__file__))
    orig_path = os.path.join(here, "..", "prompts", "prompts.json")
    with open(orig_path) as f:
        orig = json.load(f)["prompts"]
    orig_full = {h(p["prompt"]) for p in orig}
    orig_qlines = {h(question_line(p["prompt"])) for p in orig}
    orig_pairs = {(question_line(p["prompt"]),
                   normalize_answer(p["expected"])) for p in orig}
    collisions = []
    for p in prompts:
        if p["prompt_hash"] in orig_full:
            collisions.append((p["index"], "full_prompt"))
        if p["question_hash"] in orig_qlines:
            collisions.append((p["index"], "question_line"))
        if (question_line(p["prompt"]),
                normalize_answer(p["expected"])) in orig_pairs:
            collisions.append((p["index"], "question_expected_pair"))
    assert not collisions, collisions

    out = {"model": "Nanbeige/Nanbeige4.3-3B", "seed": 424242,
           "fewshot": FEWSHOT, "prompts": prompts,
           "split_proof": {
               "heldout_prompt_hashes_sha256_norm":
                   [p["prompt_hash"] for p in prompts],
               "orig100_prompt_hashes_sha256_norm":
                   sorted(orig_full),
               "intersection_full_prompt_hashes":
                   sorted({p["prompt_hash"] for p in prompts} & orig_full),
               "intersection_question_line_hashes":
                   sorted({p["question_hash"] for p in prompts} & orig_qlines),
           }}
    assert out["split_proof"]["intersection_full_prompt_hashes"] == []
    assert out["split_proof"]["intersection_question_line_hashes"] == []
    dest = os.path.join(here, "..", "prompts", "prompts_heldout.json")
    with open(dest, "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
        f.write("\n")
    print("wrote", dest, len(prompts), "collisions=0")


if __name__ == "__main__":
    main()
