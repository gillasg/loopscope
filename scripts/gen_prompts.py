#!/usr/bin/env python3
"""Deterministic 100-prompt generator (34 arithmetic / 33 logic / 33 factual).

Answers are computed programmatically where possible. Few-shot prefix is
identical for every prompt so the next-token answer format is anchored.
Run: python3 scripts/gen_prompts.py  (writes prompts/prompts.json)
"""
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
    rng = random.Random(20261210)
    items = []
    # 8 addition, 6 subtraction, 8 multiplication, 6 mixed multi-step,
    # 3 division (exact), 3 arithmetic sequences of operations (sum/square)
    for _ in range(8):
        a, b = rng.randint(12, 97), rng.randint(11, 89)
        items.append((f"What is {a} + {b}?", a + b))
    for _ in range(6):
        a, b = rng.randint(30, 99), rng.randint(11, 29)
        items.append((f"What is {a} - {b}?", a - b))
    for _ in range(8):
        a, b = rng.randint(6, 19), rng.randint(3, 17)
        items.append((f"What is {a} * {b}?", a * b))
    for _ in range(6):
        a, b, c = rng.randint(6, 15), rng.randint(3, 12), rng.randint(7, 40)
        if rng.random() < 0.5:
            items.append((f"What is ({a} * {b}) + {c}?", a * b + c))
        else:
            items.append((f"What is ({a} * {b}) - {c + 1}?", a * b - (c + 1)))
    for _ in range(3):
        b, ans = rng.randint(3, 12), rng.randint(6, 18)
        items.append((f"What is {b * ans} / {b}?", ans))
    for _ in range(3):
        a = rng.randint(4, 15)
        items.append((f"What is {a} squared?", a * a))
    assert len(items) == 34, len(items)
    return [(q(t), str(ans)) for t, ans in items]


def logic():
    rng = random.Random(777)
    items = []  # (question, answer) answer in yes/no or a number word
    # 10 parity (5 yes / 5 no by construction)
    for i in range(10):
        n = rng.randint(11, 98)
        if i % 2 == 0:
            n = n if n % 2 == 0 else n + 1
            items.append((f"Is {n} an even number? Answer yes or no.", "yes"))
        else:
            n = n if n % 2 == 1 else n + 1
            items.append((f"Is {n} an even number? Answer yes or no.", "no"))
    # 8 syllogisms (4 yes / 4 no)
    syll = [
        ("All mammals feed their young with milk. A dolphin is a mammal. "
         "Does a dolphin feed its young with milk? Answer yes or no.", "yes"),
        ("All birds have feathers. A penguin is a bird. "
         "Does a penguin have feathers? Answer yes or no.", "yes"),
        ("All metals conduct electricity. Copper is a metal. "
         "Does copper conduct electricity? Answer yes or no.", "yes"),
        ("All rectangles have four sides. A square is a rectangle. "
         "Does a square have four sides? Answer yes or no.", "yes"),
        ("All fish live in water. A shark is a fish. "
         "Does a shark live on land? Answer yes or no.", "no"),
        ("All spiders have eight legs. An insect with six legs is shown. "
         "Does a six-legged insect have eight legs like a spider? Answer yes or no.", "no"),
        ("All trees have leaves. A rock is not a tree. "
         "Does a rock grow leaves like a tree? Answer yes or no.", "no"),
        ("All prime numbers greater than 2 are odd. 9 is greater than 2 but is not prime. "
         "Is 9 prime? Answer yes or no.", "no"),
    ]
    items.extend(syll)
    # 7 comparisons (mixed yes/no)
    comps = [(47, 39), (25, 61), (88, 88), (13, 29), (72, 70), (9, 15), (100, 99)]
    for a, b in comps:
        items.append((f"Is {a} greater than {b}? Answer yes or no.",
                      "yes" if a > b else "no"))
    # 4 next-in-sequence
    seqs = [(3, 5, 7, 9), (10, 20, 30, 40), (2, 4, 8, 16), (20, 17, 14, 11)]
    for a, b, c, d in seqs:
        step = b - a
        if a == 2 and b == 4:
            nxt = 32
        else:
            nxt = d + step
        items.append((f"What is the next number in the sequence {a}, {b}, {c}, {d}, ...?",
                      str(nxt)))
    # 4 negation / category membership
    items.append(("A triangle has three sides. A circle is shown. "
                  "Does a circle have three sides? Answer yes or no.", "no"))
    items.append(("Water is a liquid at room temperature. Ice is frozen water. "
                  "Is ice a liquid at room temperature? Answer yes or no.", "no"))
    items.append(("All vowels are letters. E is a vowel. "
                  "Is E a letter? Answer yes or no.", "yes"))
    items.append(("No reptiles can fly unaided. A snake is a reptile. "
                  "Can a snake fly unaided? Answer yes or no.", "no"))
    assert len(items) == 33, len(items)
    return [(q(t), ans) for t, ans in items]


FACTUAL = [
    ("What is the capital of Japan?", "Tokyo"),
    ("What is the capital of Australia?", "Canberra"),
    ("What is the capital of Canada?", "Ottawa"),
    ("What is the capital of Brazil?", "Brasilia"),
    ("What is the capital of Egypt?", "Cairo"),
    ("What is the capital of India?", "New Delhi"),
    ("What is the capital of Germany?", "Berlin"),
    ("What is the chemical symbol for gold?", "Au"),
    ("What is the chemical symbol for iron?", "Fe"),
    ("What is the chemical symbol for oxygen?", "O"),
    ("What is the chemical symbol for silver?", "Ag"),
    ("Which planet is known as the Red Planet?", "Mars"),
    ("Which planet is closest to the Sun?", "Mercury"),
    ("Which planet is the largest in the Solar System?", "Jupiter"),
    ("How many continents are there on Earth?", "7"),
    ("What is the largest ocean on Earth?", "Pacific"),
    ("What is the longest river in the world?", "Nile"),
    ("On which continent is the Sahara Desert?", "Africa"),
    ("What gas do plants absorb from the air for photosynthesis?", "Carbon dioxide"),
    ("How many sides does a hexagon have?", "6"),
    ("How many minutes are in one hour?", "60"),
    ("How many days are in a leap year?", "366"),
    ("What is the freezing point of water in degrees Celsius?", "0"),
    ("Who wrote the play Romeo and Juliet?", "Shakespeare"),
    ("What is the currency of Japan?", "Yen"),
    ("What is the currency of the United Kingdom?", "Pound"),
    ("Which animal is known as the king of the jungle?", "Lion"),
    ("How many legs does a spider have?", "8"),
    ("What is the main language spoken in Brazil?", "Portuguese"),
    ("Which instrument measures temperature?", "Thermometer"),
    ("What color do you get by mixing blue and yellow paint?", "Green"),
    ("What is the largest mammal in the world?", "Blue whale"),
    ("How many hours are in two days?", "48"),
]


def main():
    assert len(FACTUAL) == 33, len(FACTUAL)
    groups = [("arithmetic", arithmetic()), ("logic", logic()),
              ("factual", [(q(t), a) for t, a in FACTUAL])]
    prompts, idx = [], 0
    for cat, items in groups:
        for prompt, expected in items:
            prompts.append({
                "id": f"{cat[:3]}-{idx:03d}",
                "index": idx,
                "category": cat,
                "prompt": prompt,
                "expected": expected,
                "expected_normalized": normalize_answer(expected),
            })
            idx += 1
    assert len(prompts) == 100
    out = {"model": "Nanbeige/Nanbeige4.3-3B", "seed": 20261210,
           "fewshot": FEWSHOT, "prompts": prompts}
    dest = os.path.join(os.path.dirname(__file__), "..", "prompts", "prompts.json")
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    with open(dest, "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
        f.write("\n")
    print("wrote", dest, len(prompts))


if __name__ == "__main__":
    main()
