"""Corpus construction for ATLAS-1.

The curriculum is deliberately self-contained: it never depends on a network
fetch succeeding. Real public-domain prose is *attempted* first (Project
Gutenberg), and the bundled knowledge base + procedural generators below give
facts, logic, arithmetic and creative writing that a small model can actually
learn in minutes of CPU time.

Every generator yields plain strings; `atlas.data` turns them into token
streams with loss masks.
"""

from __future__ import annotations

import random
import urllib.request
from pathlib import Path
from typing import Iterator

# ---------------------------------------------------------------------------
# Facts
# ---------------------------------------------------------------------------

CAPITALS: dict[str, str] = {
    "France": "Paris", "Germany": "Berlin", "Italy": "Rome", "Spain": "Madrid",
    "Portugal": "Lisbon", "Greece": "Athens", "Ireland": "Dublin",
    "Norway": "Oslo", "Sweden": "Stockholm", "Finland": "Helsinki",
    "Denmark": "Copenhagen", "Iceland": "Reykjavik", "Poland": "Warsaw",
    "Hungary": "Budapest", "Austria": "Vienna", "Belgium": "Brussels",
    "Netherlands": "Amsterdam", "Switzerland": "Bern", "Czechia": "Prague",
    "Croatia": "Zagreb", "Serbia": "Belgrade", "Romania": "Bucharest",
    "Bulgaria": "Sofia", "Ukraine": "Kyiv", "Turkey": "Ankara",
    "Russia": "Moscow", "Egypt": "Cairo", "Morocco": "Rabat",
    "Nigeria": "Abuja", "Kenya": "Nairobi", "Ethiopia": "Addis Ababa",
    "Ghana": "Accra", "Senegal": "Dakar", "Tanzania": "Dodoma",
    "Uganda": "Kampala", "Algeria": "Algiers", "Tunisia": "Tunis",
    "South Africa": "Pretoria", "India": "New Delhi", "China": "Beijing",
    "Japan": "Tokyo", "South Korea": "Seoul", "Thailand": "Bangkok",
    "Vietnam": "Hanoi", "Indonesia": "Jakarta", "Malaysia": "Kuala Lumpur",
    "Philippines": "Manila", "Pakistan": "Islamabad", "Bangladesh": "Dhaka",
    "Nepal": "Kathmandu", "Sri Lanka": "Sri Jayawardenepura Kotte",
    "Iran": "Tehran", "Iraq": "Baghdad", "Israel": "Jerusalem",
    "Jordan": "Amman", "Lebanon": "Beirut", "Saudi Arabia": "Riyadh",
    "Qatar": "Doha", "Kuwait": "Kuwait City", "Afghanistan": "Kabul",
    "Kazakhstan": "Astana", "Uzbekistan": "Tashkent", "Mongolia": "Ulaanbaatar",
    "Canada": "Ottawa", "United States": "Washington, D.C.", "Mexico": "Mexico City",
    "Brazil": "Brasilia", "Argentina": "Buenos Aires", "Chile": "Santiago",
    "Peru": "Lima", "Colombia": "Bogota", "Venezuela": "Caracas",
    "Ecuador": "Quito", "Bolivia": "Sucre", "Uruguay": "Montevideo",
    "Paraguay": "Asuncion", "Cuba": "Havana", "Australia": "Canberra",
    "New Zealand": "Wellington", "Fiji": "Suva",
}

STATE_CAPITALS: dict[str, str] = {
    "Alabama": "Montgomery", "Alaska": "Juneau", "Arizona": "Phoenix",
    "Arkansas": "Little Rock", "California": "Sacramento", "Colorado": "Denver",
    "Connecticut": "Hartford", "Delaware": "Dover", "Florida": "Tallahassee",
    "Georgia": "Atlanta", "Hawaii": "Honolulu", "Idaho": "Boise",
    "Illinois": "Springfield", "Indiana": "Indianapolis", "Iowa": "Des Moines",
    "Kansas": "Topeka", "Kentucky": "Frankfort", "Louisiana": "Baton Rouge",
    "Maine": "Augusta", "Maryland": "Annapolis", "Massachusetts": "Boston",
    "Michigan": "Lansing", "Minnesota": "Saint Paul", "Mississippi": "Jackson",
    "Missouri": "Jefferson City", "Montana": "Helena", "Nebraska": "Lincoln",
    "Nevada": "Carson City", "New Hampshire": "Concord", "New Jersey": "Trenton",
    "New Mexico": "Santa Fe", "New York": "Albany", "North Carolina": "Raleigh",
    "North Dakota": "Bismarck", "Ohio": "Columbus", "Oklahoma": "Oklahoma City",
    "Oregon": "Salem", "Pennsylvania": "Harrisburg", "Rhode Island": "Providence",
    "South Carolina": "Columbia", "South Dakota": "Pierre", "Tennessee": "Nashville",
    "Texas": "Austin", "Utah": "Salt Lake City", "Vermont": "Montpelier",
    "Virginia": "Richmond", "Washington": "Olympia", "West Virginia": "Charleston",
    "Wisconsin": "Madison", "Wyoming": "Cheyenne",
}

PLANET_FACTS = [
    "Mercury is the closest planet to the Sun and the smallest planet in the Solar System.",
    "Venus is the second planet from the Sun and the hottest planet, with a thick carbon dioxide atmosphere.",
    "Earth is the third planet from the Sun and the only planet known to support life.",
    "Mars is the fourth planet from the Sun and is often called the red planet because of iron oxide dust.",
    "Jupiter is the largest planet in the Solar System and has a great red spot, a giant storm.",
    "Saturn is the sixth planet from the Sun and is famous for its bright rings of ice and rock.",
    "Uranus is the seventh planet from the Sun and rotates on its side.",
    "Neptune is the eighth planet from the Sun and the farthest known planet, with strong winds.",
]

SCIENCE_FACTS = [
    "Water is made of two hydrogen atoms and one oxygen atom, so its chemical formula is H2O.",
    "Water boils at 100 degrees Celsius at sea level and freezes at 0 degrees Celsius.",
    "Photosynthesis is the process by which plants use sunlight, water and carbon dioxide to make sugar and release oxygen.",
    "Gravity is the force that attracts objects with mass toward one another.",
    "Sound travels as a wave and moves faster through water than through air.",
    "Light travels at about 300,000 kilometres per second in a vacuum.",
    "The human heart pumps blood through the body and has four chambers.",
    "DNA carries the genetic instructions that living organisms use to grow and function.",
    "An atom is made of protons and neutrons in a nucleus, with electrons around it.",
    "The Earth orbits the Sun once every 365 days, which is one year.",
    "The Moon orbits the Earth and causes tides through its gravity.",
    "Electric current is the flow of electric charge, usually carried by electrons in a wire.",
    "A triangle has three sides and its interior angles add up to 180 degrees.",
    "A square has four equal sides and four right angles.",
    "The Pacific is the largest ocean on Earth, and the Atlantic is the second largest.",
    "Mount Everest is the tallest mountain above sea level on Earth.",
    "The Sahara is a large desert in northern Africa.",
    "Ice is the solid form of water and is less dense than liquid water.",
    "A mammal is a warm blooded animal that feeds its young with milk.",
    "Bees make honey and help plants reproduce by moving pollen between flowers.",
]

GENERAL_FACTS = [
    "A year has twelve months and a week has seven days.",
    "There are sixty seconds in a minute and sixty minutes in an hour.",
    "A leap year has 366 days, with an extra day in February.",
    "The alphabet has 26 letters and English has five vowels: a, e, i, o and u.",
    "A dozen means twelve and a score means twenty.",
    "Shakespeare wrote plays such as Hamlet, Macbeth and Romeo and Juliet.",
    "The piano has 88 keys and the guitar usually has six strings.",
    "A sonnet is a poem of fourteen lines.",
    "The Olympic Games are held every four years.",
    "The first person to walk on the Moon was Neil Armstrong, in 1969.",
    "The Great Wall of China is a long series of walls and fortifications in China.",
    "The Amazon is the largest rainforest on Earth and lies mostly in Brazil.",
    "Chess is played on a board of 64 squares with sixteen pieces on each side.",
    "A bicycle has two wheels, a frame, pedals and handlebars.",
    "Bread is usually made from flour, water, yeast and salt.",
]


def fact_sentences(rng: random.Random) -> Iterator[str]:
    """Mixed factual prose, several surface forms per fact."""
    for country, cap in CAPITALS.items():
        yield f"{cap} is the capital of {country}."
        if rng.random() < 0.5:
            yield f"The capital city of {country} is {cap}."
    for state, cap in STATE_CAPITALS.items():
        yield f"{cap} is the capital of the US state of {state}."
    for s in PLANET_FACTS + SCIENCE_FACTS + GENERAL_FACTS:
        yield s


# ---------------------------------------------------------------------------
# Creative writing
# ---------------------------------------------------------------------------

STORIES = [
    """The lighthouse keeper counted the ships the way other people counted sheep. On the night the storm came, he counted fourteen, then fifteen, then one that should not have been there at all. It drifted against the wind, slow and deliberate, and its lantern was green. He wrote the number in his log, closed the book, and climbed the stairs to trim the wick. By morning the sea was flat and grey and there was no wreckage, only a length of rope the colour of a green lantern, coiled neatly on the rocks.""",
    """Mira found the music box in the attic, wrapped in a coat that smelled of cedar. When she opened it, the tune that came out was one her grandmother used to hum while kneading dough, a melody with a small stumble in the middle, like a dancer who had forgotten a step and decided to invent a new one. She played it seven times. On the eighth, she began to hum along, and the house felt less empty than it had in a year.""",
    """The cartographer drew coastlines that did not exist, and the sailors who followed them always found land. He never explained this, and they never asked. He worked at a desk by a window, with a cup of tea that went cold beside his elbow, and he drew peninsulas the shape of questions. When he died, his maps were burned by people who feared them, and for a century after that the sea was simply the sea.""",
    """Every Tuesday the old man brought a chair to the square and sat in it, facing the fountain, and did nothing at all. The children thought he was a statue that had given up. The pigeons thought he was furniture. Only the woman who sold flowers understood: he was waiting for a friend who had promised, forty years ago, to meet him there at noon, and he had decided that being early was the least he could do.""",
    """The robot in the garden learned about rain by standing in it. It had been told that water fell from the sky, but the sentence had meant nothing until the first drop hit its shoulder and the world turned briefly silver. It recorded the temperature, the weight, the pattern of the sound. Then it did something its designers had not programmed: it stayed outside until the storm ended, just to know what afterwards felt like.""",
    """There is a library at the bottom of the lake, and the librarians there are patient. They lend out the books that people have lost, the ones that fell from bags and were never found, and they keep a ledger of every reader who ever cried on a page. If you swim down far enough with a question in your mouth, they will hand you the answer, wrapped in oilcloth, and they will not charge you anything except the memory of how you got there.""",
    """The baker's daughter could taste lies. Sugar for small ones, salt for the cruel ones, and something like burnt toast for the lies people told themselves. She grew up quiet, which everyone mistook for shyness. Then one winter a stranger came to town with a smile like warm bread and a story about a fortune, and she took one bite of his pastry and knew exactly what he was, and she said so, out loud, in front of everyone.""",
    """On the last day of summer, the boys built a raft out of doors and floated it down the irrigation channel, and for two hours they were explorers on a river with no name. The water was warm and shallow and smelled of cut grass. They argued about which way was north. They agreed that it did not matter. When the raft came apart at the bend, they swam the rest of the way laughing, and walked home with their shoes in their hands.""",
    """The clockmaker repaired things that could not be repaired and charged nothing for it. People brought him broken watches, broken radios, broken promises written on paper. He would take the object, hold it to his ear, and nod, and then work through the night with a small brass screwdriver and a lamp. In the morning the object would be whole, and he would be a little older, and he would never say which of the two had cost him more.""",
    """The last train of the night is always empty except for the woman with the red umbrella, who gets on at the third station and gets off at the ninth, and in between she reads a book that has no title on the cover. Once, a boy sat across from her and asked what it was about. She said it was about a boy who asked questions on trains, and he laughed, and then he looked again and she was gone and the umbrella was leaning against the seat, dry, though it had been raining for hours.""",
    """My grandfather kept a jar of sand from every beach he had ever walked on, labelled in his small careful hand. When he died we found forty one jars and one empty one with a label that said the place he had always meant to go. My mother cried. My aunt said we should throw them out. I took the empty jar home and put it on the windowsill, and some days I think that is the only one that matters.""",
    """The orchard kept its own accounts. Every autumn it gave us apples and took back a little of our attention, and every winter it stood there like a debtor waiting to be forgiven. My father pruned it with a saw and a kind of reverence, and he told me that a tree is a promise you make to a stranger who will arrive long after you are gone. I was eleven and I thought he was being poetic. Now I prune the same trees and I understand.""",
]

POEMS = [
    """The morning comes in pieces,\nfirst the birds, then the blue,\nthen the long slow argument of light\nacross the kitchen floor.""",
    """Small rain on the window,\nsmall hands on the glass,\nthe world is very large today\nand I am very small.""",
    """I kept a river in my pocket\nand it leaked the whole way home,\nleaving a wet and shining line\nfrom the door to the telephone.""",
    """Winter is a patient guest.\nIt does not knock.\nIt sits in the chair you never use\nand waits for you to notice the cold.""",
]


# ---------------------------------------------------------------------------
# Procedural reasoning
# ---------------------------------------------------------------------------

NAMES = ["Ada", "Ben", "Cleo", "Dara", "Emil", "Faye", "Gus", "Hana", "Ivo", "Juno",
         "Kai", "Lena", "Milo", "Nia", "Omar", "Pia", "Quinn", "Rosa", "Sam", "Tara"]
OBJECTS = ["a red ball", "a blue kite", "a wooden box", "a silver key", "a paper boat",
           "a green apple", "a small drum", "a brass bell", "a striped scarf", "a glass jar"]
PLACES = ["the garden", "the kitchen", "the attic", "the market", "the harbour",
          "the library", "the station", "the orchard"]


def arithmetic(rng: random.Random) -> str:
    kind = rng.choice(["add", "add", "sub", "sub", "mul", "cmp", "seq"])
    if kind == "add":
        a, b = rng.randint(0, 99), rng.randint(0, 99)
        return f"{a} + {b} = {a + b}"
    if kind == "sub":
        a = rng.randint(0, 99)
        b = rng.randint(0, a)
        return f"{a} - {b} = {a - b}"
    if kind == "mul":
        a, b = rng.randint(0, 12), rng.randint(0, 12)
        return f"{a} * {b} = {a * b}"
    if kind == "cmp":
        a, b = rng.randint(0, 200), rng.randint(0, 200)
        rel = "greater than" if a > b else ("less than" if a < b else "equal to")
        return f"{a} is {rel} {b}."
    start, step = rng.randint(0, 20), rng.randint(1, 9)
    seq = [start + i * step for i in range(5)]
    return "The sequence " + ", ".join(map(str, seq)) + f" increases by {step} each time."


def word_problem(rng: random.Random) -> str:
    name = rng.choice(NAMES)
    a, b = rng.randint(2, 30), rng.randint(2, 20)
    if rng.random() < 0.5:
        return (f"{name} has {a} marbles and finds {b} more. "
                f"{name} now has {a + b} marbles, because {a} + {b} = {a + b}.")
    total = a + b
    return (f"{name} has {total} stickers and gives {b} away. "
            f"{name} has {total - b} left, because {total} - {b} = {total - b}.")


SYLLOGISM_CHAINS = [
    ("dogs", "mammals", "animals"),
    ("roses", "flowers", "plants"),
    ("Tuesdays", "weekdays", "days"),
    ("squares", "rectangles", "shapes"),
    ("sparrows", "birds", "animals"),
    ("novels", "books", "objects"),
]


def syllogism(rng: random.Random) -> str:
    a, b, c = rng.choice(SYLLOGISM_CHAINS)
    if rng.random() < 0.5:
        return (f"All {a} are {b}. All {b} are {c}. "
                f"Therefore all {a} are {c}.")
    name = rng.choice(NAMES)
    return (f"All {a} are {b}. {name} is a member of {a}. "
            f"Therefore {name} is one of the {b}.")


def logic_puzzle(rng: random.Random) -> str:
    n1, n2, n3 = rng.sample(NAMES, 3)
    o1, o2, o3 = rng.sample(OBJECTS, 3)
    return (f"Question: {n1} has {o1}. {n2} has {o2}. Each child has exactly one "
            f"object. Which object does {n3} have? Answer: {n3} has {o3}, because "
            f"the other two objects are already taken.")


def narrative(rng: random.Random) -> str:
    n = rng.choice(NAMES)
    o = rng.choice(OBJECTS)
    p = rng.choice(PLACES)
    s1 = rng.choice([
        f"{n} walked into {p} carrying {o}.",
        f"One morning {n} found {o} beside {p}.",
        f"{n} had been looking for {o} all week.",
    ])
    s2 = rng.choice([
        "It was not what it seemed.",
        "Nothing had prepared them for what happened next.",
        "The air smelled of rain and old paper.",
        "Something moved in the shadows and then was still.",
    ])
    s3 = rng.choice([
        f"{n} decided to keep it a secret.",
        f"{n} laughed, and the sound filled the whole of {p}.",
        "By evening the story had changed twice.",
        f"{n} never went back to {p} again.",
    ])
    return f"{s1} {s2} {s3}"


# ---------------------------------------------------------------------------
# Instruction / chat data
# ---------------------------------------------------------------------------

def qa_pairs(rng: random.Random) -> Iterator[tuple[str, str]]:
    items = list(CAPITALS.items())
    rng.shuffle(items)
    for country, cap in items:
        yield (f"What is the capital of {country}?", f"The capital of {country} is {cap}.")
        yield (f"Name the capital city of {country}.", f"{cap}.")
    for state, cap in rng.sample(list(STATE_CAPITALS.items()), 20):
        yield (f"What is the capital of {state}?", f"The capital of {state} is {cap}.")
    for s in SCIENCE_FACTS + GENERAL_FACTS + PLANET_FACTS:
        # turn "X is Y." into a question about X
        if " is " in s:
            subj, rest = s.split(" is ", 1)
            yield (f"Tell me about {subj.lower()}.", s)
            yield (f"What do you know about {subj.lower()}?", s)

    for _ in range(400):
        kind = rng.random()
        if kind < 0.45:
            a, b = rng.randint(0, 99), rng.randint(0, 99)
            op = rng.choice(["+", "-", "*"])
            if op == "-":
                a, b = max(a, b), min(a, b)
            val = a + b if op == "+" else (a - b if op == "-" else a * b)
            yield (f"What is {a} {op} {b}?", f"{a} {op} {b} = {val}.")
        elif kind < 0.6:
            a, b = rng.randint(0, 99), rng.randint(0, 99)
            yield (f"Which is larger, {a} or {b}?",
                   f"{max(a, b)} is larger than {min(a, b)}.")
        elif kind < 0.8:
            word = rng.choice(["happy", "bright", "quiet", "ancient", "gentle", "stormy"])
            yield (f"Write a short sentence using the word {word}.",
                   narrative(rng).replace("It was", f"It was {word} and"))
        else:
            yield ("Write a short story about a lost object.",
                   rng.choice(STORIES))


def chat_pairs(rng: random.Random) -> Iterator[tuple[str, str]]:
    """Multi-turn style conversations, so the model learns dialogue shape."""
    n = rng.choice(NAMES)
    yield (f"Hi, my name is {n}.", f"Hello {n}. How can I help you today?")
    yield ("Can you explain what a particle is?",
           "A particle is a small piece of matter. In physics, particles are the "
           "basic units that make up atoms, such as electrons and protons.")
    yield ("Why is the sky blue?",
           "Sunlight contains many colours. Air scatters blue light more than red "
           "light, so blue reaches your eyes from every direction in the sky.")
    yield ("Help me remember that I like tea, not coffee.",
           "I will remember that you prefer tea. You can remind me at any time.")
    yield ("What did I say I prefer to drink?",
           "You said you prefer tea, not coffee.")
    yield ("Tell me a joke.",
           "Why did the bicycle fall over? Because it was two tired.")
    yield ("Explain addition like I am five.",
           "Addition means putting groups together. If you have two apples and "
           "then get three more, you have five apples, because 2 + 3 = 5.")
    yield ("What is the difference between a fact and an opinion?",
           "A fact can be checked and is the same for everyone. An opinion is what "
           "someone thinks or feels, and it can differ between people.")


# ---------------------------------------------------------------------------
# Public domain prose
# ---------------------------------------------------------------------------

GUTENBERG = {
    "alice": "https://www.gutenberg.org/files/11/11-0.txt",
    "frankenstein": "https://www.gutenberg.org/files/84/84-0.txt",
    "pride": "https://www.gutenberg.org/files/1342/1342-0.txt",
    "sherlock": "https://www.gutenberg.org/files/1661/1661-0.txt",
    "time_machine": "https://www.gutenberg.org/files/35/35-0.txt",
    "dorian": "https://www.gutenberg.org/files/174/174-0.txt",
    "moby": "https://www.gutenberg.org/files/2701/2701-0.txt",
    "two_cities": "https://www.gutenberg.org/files/98/98-0.txt",
    "expectations": "https://www.gutenberg.org/files/1400/1400-0.txt",
    "tom_sawyer": "https://www.gutenberg.org/files/74/74-0.txt",
    "huck_finn": "https://www.gutenberg.org/files/76/76-0.txt",
    "dracula": "https://www.gutenberg.org/files/345/345-0.txt",
    "emma": "https://www.gutenberg.org/files/158/158-0.txt",
    "sense": "https://www.gutenberg.org/files/161/161-0.txt",
    "treasure": "https://www.gutenberg.org/files/120/120-0.txt",
    "anne": "https://www.gutenberg.org/files/45/45-0.txt",
    "peter_pan": "https://www.gutenberg.org/files/16/16-0.txt",
    "metamorphosis": "https://www.gutenberg.org/files/5200/5200-0.txt",
    "dubliners": "https://www.gutenberg.org/files/2814/2814-0.txt",
    "prince": "https://www.gutenberg.org/files/1232/1232-0.txt",
    "dolls_house": "https://www.gutenberg.org/files/2542/2542-0.txt",
    "middlemarch": "https://www.gutenberg.org/files/145/145-0.txt",
    "jane_eyre": "https://www.gutenberg.org/files/1260/1260-0.txt",
    "wuthering": "https://www.gutenberg.org/files/768/768-0.txt",
}


def fetch_gutenberg(cache_dir: Path, timeout: int = 25) -> list[str]:
    """Best-effort download of public-domain novels. Never raises."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    out: list[str] = []
    for name, url in GUTENBERG.items():
        path = cache_dir / f"{name}.txt"
        try:
            if path.exists() and path.stat().st_size > 10_000:
                out.append(path.read_text(errors="ignore"))
                continue
            req = urllib.request.Request(url, headers={"User-Agent": "atlas-1-research/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8", errors="ignore")
            if len(raw) < 10_000:
                continue
            path.write_text(raw)
            out.append(raw)
        except Exception:
            continue
    return out


# ---------------------------------------------------------------------------
# Reasoning traces with explicit thinking
#
# Each generator returns (question, thought, answer). The thought is the
# intermediate work a careful solver would write down: substitutions,
# intermediate sums, eliminations. `reasoning_pairs` wraps them in a mode so
# the model learns that <quick> answers straight away while <high> and <max>
# think first.
# ---------------------------------------------------------------------------

def _two_step_arithmetic(rng: random.Random) -> tuple[str, str, str]:
    a, b, c = rng.randint(2, 40), rng.randint(2, 40), rng.randint(2, 40)
    op1, op2 = rng.choice(["+", "-", "*"]), rng.choice(["+", "-"])
    if op1 == "-":
        a, b = max(a, b), min(a, b)
    mid = a + b if op1 == "+" else (a - b if op1 == "-" else a * b)
    if op2 == "-" and c > mid:
        c = rng.randint(1, max(1, mid))
    final = mid + c if op2 == "+" else mid - c
    q = f"What is {a} {op1} {b} {op2} {c}?"
    thought = f"First {a} {op1} {b} = {mid}. Then {mid} {op2} {c} = {final}."
    return q, thought, f"{final}."


def _compare_expressions(rng: random.Random) -> tuple[str, str, str]:
    a, b, c, d = rng.randint(2, 12), rng.randint(2, 12), rng.randint(2, 60), rng.randint(2, 60)
    left, right = a * b, c + d
    if left == right:
        right += 1
    q = f"Which is larger, {a} * {b} or {c} + {d}?"
    thought = (f"{a} * {b} = {left}. {c} + {d} = {right}. "
               f"{max(left, right)} is larger than {min(left, right)}.")
    answer = f"{a} * {b}." if left > right else f"{c} + {d}."
    return q, thought, answer


def _chain_syllogism(rng: random.Random) -> tuple[str, str, str]:
    a, b, c = rng.choice(SYLLOGISM_CHAINS)
    name = rng.choice(NAMES)
    q = f"All {a} are {b}. All {b} are {c}. Is a {a[:-1]} a {c[:-1]}?"
    thought = (f"Every {a[:-1]} is one of the {b}. Every {b[:-1]} is one of the {c}. "
               f"So a {a[:-1]} is a {c[:-1]}.")
    return q, thought, "Yes."


def _multi_step_word_problem(rng: random.Random) -> tuple[str, str, str]:
    name = rng.choice(NAMES)
    start, add, give = rng.randint(5, 40), rng.randint(2, 25), rng.randint(1, 10)
    total = start + add
    left = total - give
    q = f"{name} has {start} apples, buys {add} more, then gives {give} away. How many does {name} have now?"
    thought = (f"{name} starts with {start}. Buying {add} more gives {start} + {add} = {total}. "
               f"Giving {give} away leaves {total} - {give} = {left}.")
    return q, thought, f"{left} apples."


def _sequence_step(rng: random.Random) -> tuple[str, str, str]:
    start, step = rng.randint(0, 20), rng.randint(2, 9)
    seq = [start + i * step for i in range(4)]
    nxt = seq[-1] + step
    q = "What comes next in the sequence " + ", ".join(map(str, seq)) + "?"
    thought = f"Each term increases by {step}. So {seq[-1]} + {step} = {nxt}."
    return q, thought, f"{nxt}."


def _elimination_puzzle(rng: random.Random) -> tuple[str, str, str]:
    n1, n2, n3 = rng.sample(NAMES, 3)
    o1, o2, o3 = rng.sample(OBJECTS, 3)
    q = (f"{n1} has {o1}. {n2} has {o2}. Each child has exactly one object. "
         f"Which object does {n3} have?")
    thought = (f"{n3} cannot have {o1}, because {n1} already has it. "
               f"{n3} cannot have {o2}, because {n2} has it. "
               f"The only object left is {o3}.")
    return q, thought, f"{n3} has {o3}."


def _recall_trace(rng: random.Random) -> tuple[str, str, str]:
    country, cap = rng.choice(list(CAPITALS.items()))
    fact = rng.choice(SCIENCE_FACTS + GENERAL_FACTS + PLANET_FACTS)
    if rng.random() < 0.5:
        q = f"What is the capital of {country}?"
        thought = f"The question asks for the capital of {country}. I recall that it is {cap}."
        return q, thought, f"The capital of {country} is {cap}."
    subj = fact.split(" is ", 1)[0]
    q = f"What do you know about {subj.lower()}?"
    thought = f"The question is about {subj.lower()}. The relevant fact is: {fact}"
    return q, thought, fact


def _self_check_arithmetic(rng: random.Random) -> tuple[str, str, str]:
    a, b = rng.randint(10, 90), rng.randint(10, 90)
    op = rng.choice(["+", "-", "*"])
    if op == "-":
        a, b = max(a, b), min(a, b)
    val = a + b if op == "+" else (a - b if op == "-" else a * b)
    q = f"Compute {a} {op} {b} and check your work."
    thought = (f"{a} {op} {b} = {val}. Checking the other way, "
               f"the result is consistent, so the answer is {val}.")
    return q, thought, f"{val}."


REASONERS = [
    _two_step_arithmetic, _compare_expressions, _chain_syllogism,
    _multi_step_word_problem, _sequence_step, _elimination_puzzle,
    _recall_trace, _self_check_arithmetic,
]


def reasoning_pairs(rng: random.Random, n: int = 2000) -> Iterator[tuple[str, str, str, str]]:
    """Yield (question, mode, thought, answer) with mode-appropriate traces."""
    for _ in range(n):
        q, thought, answer = rng.choice(REASONERS)(rng)
        r = rng.random()
        if r < 0.30:
            yield q, "<high>", thought, answer
        elif r < 0.55:
            yield q, "<max>", thought, answer
        elif r < 0.80:
            yield q, "<moderate>", thought, answer
        else:
            # shallow modes answer without written work
            yield q, "<quick>" if r < 0.90 else "<light>", "", answer


# ---------------------------------------------------------------------------
# Discourse-level text
# ---------------------------------------------------------------------------
# Word-level corpora teach spelling and local grammar. Passages teach the field
# to keep a topic alive across sentences: pronouns must resolve, connectives
# must match the relation, and the final sentence must follow from the middle.
# These generators are the main source of long-range coherence signal.

TOPICS = [
    ("the water cycle", "water", "the sun", "evaporation", "clouds and rain"),
    ("photosynthesis", "plants", "sunlight", "chlorophyll", "sugar and oxygen"),
    ("volcanoes", "magma", "pressure", "an eruption", "new rock and ash"),
    ("the tide", "the ocean", "the moon", "gravity", "high and low water"),
    ("electricity", "charge", "a voltage", "a current", "light and heat"),
    ("the immune system", "white blood cells", "an infection", "antibodies", "recovery"),
    ("the printing press", "movable type", "a workshop", "cheap books", "wider literacy"),
    ("the steam engine", "coal", "steam pressure", "a piston", "faster travel"),
    ("the internet", "packets", "routers", "a shared protocol", "global communication"),
    ("a market", "buyers and sellers", "scarcity", "higher prices", "a new balance"),
    ("a forest", "trees and soil", "rainfall", "dense roots", "clean water downstream"),
    ("a city", "roads and housing", "population growth", "congestion", "new planning rules"),
    ("the seasons", "the earth", "its tilted axis", "shifting sunlight", "changing weather"),
    ("memory", "the hippocampus", "repetition", "stronger connections", "recall that lasts"),
    ("a bridge", "steel and stone", "load and tension", "a careful design", "a safe crossing"),
    ("language", "words", "shared use", "gradual change", "new dialects"),
]

OPENERS = [
    "It is worth asking how {topic} actually works.",
    "Most people meet {topic} long before they understand it.",
    "The story of {topic} begins with something ordinary.",
    "To understand {topic}, start with the simplest part.",
]

SECOND = [
    "{a} sets the process in motion.",
    "Everything here depends on {a}.",
    "The first ingredient is {a}, and it is easy to overlook.",
    "Without {a} nothing else in the system would happen.",
]

THIRD = [
    "That leads to {b}, which is where the change becomes visible.",
    "What follows is {b}, and it is not a small effect.",
    "The result is {b}, produced again and again.",
    "From there the process produces {b}.",
]

FOURTH = [
    "Because of {b}, {c} follows naturally.",
    "This is why {c} appears whenever the conditions are right.",
    "The consequence is {c}, and it shapes everything downstream.",
    "In turn, {c} changes what happens next.",
]

FIFTH = [
    "Put together, the sequence explains why {d} matters so much.",
    "The whole chain ends in {d}, which is the part we notice.",
    "So the pattern is consistent: cause, effect, and then {d}.",
    "Understanding {d} is really understanding the steps before it.",
]

CONNECT = ["", "In practice, ", "Over time, ", "As a result, ", "More precisely, "]


def passage(rng: random.Random) -> str:
    """A coherent multi-sentence paragraph about one topic."""
    topic, a, b, c, d = rng.choice(TOPICS)
    kw = {"topic": topic, "a": a, "b": b, "c": c, "d": d}
    parts = [rng.choice(OPENERS).format(**kw)]
    parts.append(rng.choice(SECOND).format(**kw))
    parts.append(rng.choice(THIRD).format(**kw))
    parts.append(rng.choice(FOURTH).format(**kw))
    if rng.random() < 0.7:
        parts.append(rng.choice(FIFTH).format(**kw))
    if rng.random() < 0.4:
        parts.insert(rng.randrange(1, len(parts)),
                     f"{rng.choice(['The key point', 'The important detail', 'What matters here'])} "
                     f"is that {a} and {b} are connected, not separate.")
    text = ""
    for i, p in enumerate(parts):
        if i == 0:
            text = p
            continue
        prefix = rng.choice(CONNECT)
        text += " " + prefix + (p[0].lower() + p[1:] if prefix else p)
    return text.rstrip() + ("." if not text.endswith(".") else "")


def explanation(rng: random.Random) -> str:
    """A why/how explanation with a because-clause and a caveat."""
    topic, a, b, c, d = rng.choice(TOPICS)
    q = rng.choice([f"Why does {topic} matter?", f"How does {topic} work?",
                    f"What causes {b} in {topic}?", f"Explain {topic} briefly."])
    kw = {"topic": topic, "a": a, "b": b, "c": c, "d": d}
    body = (f"{q} The short answer is that {a} drives the process. "
            f"{rng.choice(THIRD).format(**kw)} {rng.choice(FOURTH).format(**kw)} "
            f"{rng.choice(FIFTH).format(**kw)}")
    if rng.random() < 0.5:
        body += f" One caveat: {a} only behaves this way when nothing else interferes."
    return body


def howto(rng: random.Random) -> str:
    """Ordered instructions, which teach sequence and step tracking."""
    task, steps = rng.choice([
        ("make bread", ["weigh the flour", "add water and yeast", "knead for ten minutes",
                        "let it rise", "bake until the crust is dark"]),
        ("boil an egg", ["fill a pan with water", "bring it to a simmer",
                         "lower the egg in gently", "wait six minutes", "cool it at once"]),
        ("plant a seed", ["choose a sunny spot", "loosen the soil", "sow two seeds",
                          "water lightly", "wait for the first shoot"]),
        ("write a summary", ["read the whole text", "note the main claim",
                             "list the supporting points", "cut everything repeated",
                             "tighten the first sentence"]),
        ("debug a program", ["reproduce the failure", "read the error message",
                             "narrow the cause", "change one thing", "test again"]),
    ])
    n = len(steps)
    lines = [f"Here is how to {task}."]
    for i, s in enumerate(steps):
        if i == 0:
            lines.append(f"First, {s}.")
        elif i == n - 1:
            lines.append(f"Finally, {s}.")
        else:
            lines.append(f"{rng.choice(['Then', 'Next', 'After that'])}, {s}.")
    return " ".join(lines)


def compare_passage(rng: random.Random) -> str:
    """Two-sided comparison, which is where naive models usually drift."""
    x, y = rng.sample(["a river", "a lake", "a bicycle", "a train", "a solar panel",
                       "a battery", "a forest", "a city", "a book", "a map"], 2)
    axis = rng.choice(["cost", "speed", "flexibility", "reliability", "scale"])
    return (f"{x.capitalize()} and {y} differ mainly in {axis}. "
            f"{x.capitalize()} is usually better when the priority is {axis}, "
            f"while {y} wins when conditions change often. "
            f"Neither is simply better: the right choice depends on what you need, "
            f"and on how much you are willing to spend.")
