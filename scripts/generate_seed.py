"""Generate the synthetic seed data for Desk.

Creates (deterministically, seed=42):
  data/catalog.csv               ~200 products
  data/orders.db                 ~500 orders (SQLite: customers, orders, order_lines)
  data/planted_mismatches.json   answer key for the 10 planted pricing mismatches (Challenge 12)

Policies and emails are hand-written markdown/text files under data/policies and data/emails.

Run:  python scripts/generate_seed.py
"""

from __future__ import annotations

import csv
import json
import random
import sqlite3
from datetime import date, timedelta
from itertools import product
from pathlib import Path

SEED = 42
TODAY = date(2026, 12, 3)  # fixed "today" so the data never drifts
QUARTER_START = date(2026, 9, 1)
QUARTER_END = date(2026, 11, 30)

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

rng = random.Random(SEED)


def round5(x: float) -> int:
    return int(round(x / 5.0) * 5)


# --------------------------------------------------------------------------- catalog

def _valves():
    sizes = {"1/2-inch": 0.5, "3/4-inch": 0.7, "1-inch": 1.0, "1.5-inch": 1.5, "2-inch": 2.0, "3-inch": 3.2, "4-inch": 4.5}
    mats = {"Brass": 1.0, "Stainless Steel": 1.6, "Cast Iron": 0.9, "PVC": 0.35}
    types = {"Ball": 1.0, "Gate": 1.1, "Globe": 1.3, "Check": 0.9, "Butterfly": 1.4}
    combos = [c for c in product(sizes, mats, types)]
    rng.shuffle(combos)
    forced = [("2-inch", "Brass", "Ball"), ("2-inch", "Brass", "Gate")]
    combos = [c for c in combos if c not in forced][:18]
    combos = combos[:10] + forced + combos[10:]  # index 10 -> MS-VLV-0200
    out = []
    for s, m, t in combos:
        price = 900 * sizes[s] * mats[m] * types[t] * rng.uniform(0.9, 1.1)
        pressure = rng.choice(["150 psi", "300 psi", "600 psi"]) if m != "PVC" else "150 psi"
        out.append((f"{s} {m} {t} Valve", round5(price), "each",
                    f"size={s}; material={m}; type={t}; pressure_rating={pressure}"))
    return out


def _fittings():
    sizes = {"1/2-inch": 0.5, "1-inch": 1.0, "2-inch": 2.0, "3-inch": 3.0}
    mats = {"Galvanized Steel": 1.0, "Brass": 1.8, "PVC": 0.3, "Stainless Steel": 2.2}
    types = ["90-degree Elbow", "Tee", "Coupling", "Reducer", "Union", "Flange"]
    combos = list(product(sizes, mats, types))
    rng.shuffle(combos)
    return [(f"{s} {m} {t}", round5(120 * sizes[s] * mats[m] * rng.uniform(0.85, 1.2)), "each",
             f"size={s}; material={m}; type={t}") for s, m, t in combos[:20]]


def _fasteners():
    sizes = ["M6", "M8", "M10", "M12", "M16", "M20"]
    grades = {"Grade 8.8 Zinc-Plated": 1.0, "A2 Stainless": 1.7, "A4 Stainless": 2.3}
    types = {"Hex Bolt": 1.0, "Socket Cap Screw": 1.2, "Hex Nut": 0.4, "Flat Washer": 0.2, "Anchor Bolt": 1.8}
    combos = list(product(sizes, grades, types))
    rng.shuffle(combos)
    out = []
    for s, g, t in combos[:20]:
        pack = 100 if s in ("M6", "M8", "M10") else 50
        price = 400 * (sizes.index(s) + 1) * 0.5 * grades[g] * types[t] * rng.uniform(0.9, 1.1)
        out.append((f"{s} {t}, {g} (box of {pack})", round5(max(price, 60)), "box",
                    f"thread={s}; grade={g}; type={t}; pack_qty={pack}"))
    return out


def _pumps():
    powers = {"0.5 HP": 0.5, "1 HP": 1, "2 HP": 2, "3 HP": 3, "5 HP": 5, "7.5 HP": 7.5}
    types = {"Centrifugal": 1.0, "Submersible": 1.3, "Diaphragm": 1.6, "Gear": 1.8}
    combos = list(product(powers, types))
    rng.shuffle(combos)
    return [(f"{p} {t} Pump", round5(9000 * powers[p] ** 0.8 * types[t] * rng.uniform(0.9, 1.1)), "each",
             f"power={p}; type={t}; phase={'single' if powers[p] <= 2 else 'three'}") for p, t in combos[:20]]


def _bearings():
    series = ["6202", "6204", "6205", "6206", "6208", "6210", "6305", "6308", "6310"]
    types = {"Deep Groove Ball": 1.0, "Tapered Roller": 1.9, "Pillow Block": 2.6, "Thrust": 1.4}
    combos = list(product(series, types))
    rng.shuffle(combos)
    return [(f"{s} {t} Bearing", round5(180 * (1 + series.index(s) * 0.35) * types[t] * rng.uniform(0.9, 1.1)), "each",
             f"series={s}; type={t}") for s, t in combos[:20]]


def _hoses():
    sizes = {"1/2-inch": 0.6, "3/4-inch": 0.8, "1-inch": 1.0, "2-inch": 1.9}
    types = {"Hydraulic": 2.0, "Air": 0.8, "Water Suction": 1.0, "Chemical Transfer": 2.4}
    lengths = [10, 15, 30]
    combos = list(product(sizes, types, lengths))
    rng.shuffle(combos)
    return [(f"{s} {t} Hose ({l} m)", round5(95 * l * sizes[s] * types[t] * rng.uniform(0.9, 1.1)), "roll",
             f"diameter={s}; type={t}; length_m={l}") for s, t, l in combos[:20]]


def _electrical():
    ratings = {"16A": 1.0, "32A": 1.5, "63A": 2.4, "125A": 4.0}
    types = {"MCB Circuit Breaker": 450, "Contactor": 1800, "IP66 Junction Box": 650,
             "Industrial Plug & Socket": 900, "Cable Gland Set": 300}
    combos = list(product(ratings, types))
    rng.shuffle(combos)
    return [(f"{r} {t}", round5(types[t] * ratings[r] * rng.uniform(0.9, 1.1)), "each",
             f"rating={r}; type={t}") for r, t in combos[:20]]


def _ppe():
    items = [
        ("Safety Helmet", ["White", "Yellow", "Blue", "Red"], 350, "each"),
        ("Nitrile Gloves (box of 100)", ["Size M", "Size L", "Size XL"], 650, "box"),
        ("Safety Goggles", ["Clear", "Tinted", "Anti-fog", "Over-spectacle"], 280, "each"),
        ("Ear Muffs", ["SNR 27dB", "SNR 31dB"], 900, "each"),
        ("Hi-Vis Vest", ["Orange", "Lime", "Yellow"], 220, "each"),
        ("Steel-Toe Safety Boots", ["Size 8", "Size 9", "Size 10", "Size 11"], 2400, "pair"),
    ]
    combos = [(n, v, p, u) for n, vs, p, u in items for v in vs]
    rng.shuffle(combos)
    return [(f"{n} - {v}", round5(p * rng.uniform(0.9, 1.15)), u, f"type={n}; variant={v}")
            for n, v, p, u in combos[:20]]


def _chemicals():
    types = {
        "Industrial Degreaser": ("Class 3 Flammable", 380),
        "Two-Part Epoxy Adhesive": ("Class 9 Misc", 650),
        "Anaerobic Thread Sealant": ("Not regulated", 520),
        "Cutting Oil": ("Not regulated", 300),
        "Anti-Rust Spray": ("Class 2.1 Flammable Gas", 260),
        "Solvent Cleaner": ("Class 3 Flammable", 420),
    }
    sizes = {"500 ml": 0.5, "1 L": 1, "5 L": 4.2, "20 L": 15}
    combos = list(product(types, sizes))
    rng.shuffle(combos)
    out = []
    for t, s in combos[:20]:
        if t == "Anti-Rust Spray" and s in ("5 L", "20 L"):
            s = "500 ml"
        hz, base = types[t]
        out.append((f"{t} {s}", round5(base * sizes[s] * rng.uniform(0.9, 1.1)), "each",
                    f"type={t}; volume={s}; hazmat_class={hz}"))
    # de-duplicate names caused by the spray size fix
    seen, uniq = set(), []
    for row in out:
        if row[0] not in seen:
            seen.add(row[0]); uniq.append(row)
    while len(uniq) < 20:
        t = rng.choice(list(types)); s = rng.choice(["500 ml", "1 L"])
        name = f"{t} {s} (twin pack)"
        if name not in seen:
            seen.add(name)
            uniq.append((name, round5(types[t][1] * sizes[s] * 1.9), "pack", f"type={t}; volume={s} x2; hazmat_class={types[t][0]}"))
    return uniq


def _tools():
    items = [
        ("Pipe Wrench", ["10-inch", "14-inch", "18-inch", "24-inch"], 650),
        ("Torque Wrench", ["1/2-inch drive 40-200 Nm", "3/8-inch drive 10-60 Nm"], 4200),
        ("Angle Grinder", ["4-inch 850W", "5-inch 1200W"], 3500),
        ("Cordless Drill", ["18V with 2 batteries", "12V compact"], 6500),
        ("Socket Set", ["40-piece", "94-piece"], 2800),
        ("Digital Multimeter", ["Basic", "True-RMS"], 1900),
        ("Pipe Threader", ["Manual 1/2-2 inch", "Electric 1/2-2 inch"], 8500),
        ("Bench Vise", ["4-inch", "6-inch"], 3100),
        ("Hacksaw", ["12-inch with 5 blades", "Junior 6-inch"], 450),
    ]
    combos = [(n, v, p) for n, vs, p in items for v in vs]
    rng.shuffle(combos)
    return [(f"{n} {v}", round5(p * rng.uniform(0.9, 1.15)), "each", f"type={n}; variant={v}")
            for n, v, p in combos[:20]]


CATEGORIES = [
    ("VLV", "Valves", _valves), ("FIT", "Pipe Fittings", _fittings), ("FST", "Fasteners", _fasteners),
    ("PMP", "Pumps", _pumps), ("BRG", "Bearings", _bearings), ("HSE", "Hoses", _hoses),
    ("ELC", "Electrical", _electrical), ("PPE", "Safety & PPE", _ppe),
    ("CHM", "Chemicals & Adhesives", _chemicals), ("TLS", "Tools", _tools),
]


def build_catalog() -> list[dict]:
    rows = []
    for code, cat, fn in CATEGORIES:
        items = fn()
        assert len(items) == 20, (code, len(items))
        for i, (name, price, unit, specs) in enumerate(items):
            stock = 0 if rng.random() < 0.15 else rng.randint(5, 800)
            rows.append({
                "sku": f"MS-{code}-{100 + i * 10:04d}",
                "name": name,
                "category": cat,
                "unit_price": price,
                "unit": unit,
                "stock": stock,
                "hazardous": "yes" if code == "CHM" and "Not regulated" not in specs else "no",
                "specs": specs,
            })
    return rows


# --------------------------------------------------------------------------- orders

CUSTOMERS = [
    ("Apex Industries", "Pune", "gold"), ("Bharat Fabricators", "Chennai", "silver"),
    ("Coastal Marine Works", "Kochi", "standard"), ("Deccan Pumps & Motors", "Hyderabad", "gold"),
    ("Everest Construction", "Delhi", "silver"), ("Fusion Auto Components", "Gurugram", "gold"),
    ("Ganga Water Systems", "Kanpur", "standard"), ("Horizon Refineries", "Jamnagar", "gold"),
    ("Indus Textiles", "Surat", "standard"), ("Jaipur Metalcraft", "Jaipur", "standard"),
    ("Kaveri Agro Processing", "Mysuru", "silver"), ("Lakshmi Steel Rolling", "Coimbatore", "silver"),
    ("Malabar Food Industries", "Kozhikode", "standard"), ("Narmada Chemicals", "Vadodara", "gold"),
    ("Orion Packaging", "Noida", "standard"), ("Pioneer HVAC Solutions", "Bengaluru", "silver"),
    ("Quantum Electricals", "Nashik", "standard"), ("Rajdhani Builders", "Lucknow", "silver"),
    ("Sahyadri Paper Mills", "Kolhapur", "standard"), ("Tirupati Plastics", "Tirupati", "standard"),
    ("Udaan Aerospace Parts", "Bengaluru", "gold"), ("Vindhya Cement", "Satna", "silver"),
    ("Western Ghats Breweries", "Goa", "standard"), ("Yamuna Dairy Equipment", "Mathura", "standard"),
    ("Zenith Pharma Utilities", "Ahmedabad", "silver"),
]

CARRIERS = {"BlueDart": 2, "Delhivery": 4, "DTDC": 5, "Gati": 6, "Safexpress": 5}  # carrier -> SLA days


def _email_for(name: str) -> str:
    slug = "".join(ch for ch in name.lower().replace("&", "and") if ch.isalnum() or ch == " ").split()
    return f"purchase@{''.join(slug[:2])}.example.in"


def build_orders(catalog: list[dict]):
    by_sku = {r["sku"]: r for r in catalog}
    skus = list(by_sku)
    weights = [3 if c[0] == "Apex Industries" else 1 for c in CUSTOMERS]

    orders, lines = [], []
    span = (QUARTER_END - QUARTER_START).days
    for n in range(500):
        oid = f"MS-{10001 + n}"
        cust_id = rng.choices(range(1, len(CUSTOMERS) + 1), weights=weights)[0]
        odate = QUARTER_START + timedelta(days=rng.randint(0, span))
        carrier = rng.choice(list(CARRIERS))
        promised = odate + timedelta(days=CARRIERS[carrier] + 2)
        age = (TODAY - odate).days
        shipped = delivered = None
        notes = ""

        r = rng.random()
        if r < 0.04:
            status = "cancelled"
            notes = rng.choice(["Customer cancelled: duplicate PO", "Customer cancelled: project on hold"])
        elif age <= 2:
            status = "pending"
        elif age <= 6:
            status = rng.choice(["processing", "shipped"])
            if status == "shipped":
                shipped = odate + timedelta(days=1)
        else:
            r2 = rng.random()
            shipped = odate + timedelta(days=rng.randint(1, 2))
            if r2 < 0.85:
                status = "delivered"
                delivered = min(promised + timedelta(days=rng.choice([-1, 0, 0, 0, 1, 2])), TODAY - timedelta(days=1))
            elif r2 < 0.89:
                status = "returned"
                delivered = promised
                notes = rng.choice(["Return received: wrong size", "Return received: damaged in transit"])
            else:
                status = "delayed"
                shipped = None
                notes = "Backordered: awaiting stock"

        tracking = f"{carrier[:3].upper()}{rng.randint(10**8, 10**9 - 1)}" if shipped else None

        n_lines = rng.choices([1, 2, 3, 4, 5], weights=[30, 30, 20, 12, 8])[0]
        total = 0
        for sku in rng.sample(skus, n_lines):
            item = by_sku[sku]
            qty = rng.choice([1, 2, 5, 10, 20, 25, 50, 100, 150, 250, 400]) if item["unit_price"] < 2000 else rng.randint(1, 6)
            price = item["unit_price"]
            lines.append({"order_id": oid, "sku": sku, "quantity": qty, "unit_price": price, "line_total": qty * price})
            total += qty * price

        orders.append({
            "id": oid, "customer_id": cust_id, "status": status,
            "order_date": odate.isoformat(), "promised_date": promised.isoformat(),
            "shipped_date": shipped.isoformat() if shipped else None,
            "delivered_date": delivered.isoformat() if delivered else None,
            "carrier": carrier, "tracking_number": tracking, "total": total, "notes": notes,
        })

    _force_fixtures(orders, lines, by_sku)
    planted = _plant_mismatches(orders, lines, by_sku)
    return orders, lines, planted


def _force_fixtures(orders, lines, by_sku):
    """Make sure the scenarios named in the challenge PDF exist."""
    idx = {o["id"]: o for o in orders}

    # MS-10422: in transit right now (Challenge 5 "Where is order MS-10422 right now?")
    o = idx["MS-10422"]
    o.update(status="shipped", order_date="2026-11-27", shipped_date="2026-11-29",
             promised_date="2026-12-04", delivered_date=None, carrier="Delhivery",
             tracking_number="DEL482915736", notes="")

    # Apex Industries (customer 1): exactly 5 orders delayed by more than 5 days (Challenge 6/7 task)
    apex = [o for o in orders if o["customer_id"] == 1 and o["status"] != "cancelled"
            and date.fromisoformat(o["order_date"]) <= TODAY - timedelta(days=25)]
    for o in [o for o in orders if o["customer_id"] == 1 and o["status"] == "delayed"]:
        o.update(status="delivered", delivered_date=min(o["promised_date"], (TODAY - timedelta(days=1)).isoformat()), notes="",
                 shipped_date=o["order_date"], tracking_number=f"{o['carrier'][:3].upper()}{rng.randint(10**8, 10**9 - 1)}")
    for o in apex[:5]:
        o.update(status="delayed", shipped_date=None, delivered_date=None, tracking_number=None,
                 notes="Backordered: awaiting stock")


def _plant_mismatches(orders, lines, by_sku):
    """Overcharge/undercharge one line in 10 orders. Totals stay internally consistent,
    so the only way to find them is to compare against the catalog."""
    factors = [1.08, 1.12, 1.15, 1.20, 0.85, 1.25, 1.10, 0.90, 1.18, 1.30]
    candidates = [o for o in orders if o["status"] not in ("cancelled",) and o["id"] != "MS-10422"]
    chosen = rng.sample(candidates, 10)
    planted = []
    for o, f in zip(chosen, factors):
        ol = [l for l in lines if l["order_id"] == o["id"]]
        line = rng.choice(ol)
        catalog_price = by_sku[line["sku"]]["unit_price"]
        wrong = round5(catalog_price * f)
        if wrong == catalog_price:
            wrong += 5
        line["unit_price"] = wrong
        line["line_total"] = wrong * line["quantity"]
        o["total"] = sum(l["line_total"] for l in ol)
        planted.append({"order_id": o["id"], "sku": line["sku"], "quantity": line["quantity"],
                        "catalog_price": catalog_price, "charged_price": wrong,
                        "difference_per_unit": wrong - catalog_price})
    return sorted(planted, key=lambda p: p["order_id"])


# --------------------------------------------------------------------------- write

def write_all():
    DATA.mkdir(exist_ok=True)
    catalog = build_catalog()
    with open(DATA / "catalog.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(catalog[0]))
        w.writeheader(); w.writerows(catalog)

    orders, lines, planted = build_orders(catalog)
    db_path = DATA / "orders.db"
    db_path.unlink(missing_ok=True)
    con = sqlite3.connect(db_path)
    con.executescript("""
        CREATE TABLE customers (
            id INTEGER PRIMARY KEY, name TEXT NOT NULL, email TEXT NOT NULL,
            city TEXT, tier TEXT CHECK (tier IN ('gold','silver','standard')));
        CREATE TABLE orders (
            id TEXT PRIMARY KEY, customer_id INTEGER NOT NULL REFERENCES customers(id),
            status TEXT NOT NULL CHECK (status IN ('pending','processing','shipped','delivered','delayed','cancelled','returned')),
            order_date TEXT NOT NULL, promised_date TEXT NOT NULL, shipped_date TEXT, delivered_date TEXT,
            carrier TEXT, tracking_number TEXT, total INTEGER NOT NULL, notes TEXT DEFAULT '');
        CREATE TABLE order_lines (
            id INTEGER PRIMARY KEY AUTOINCREMENT, order_id TEXT NOT NULL REFERENCES orders(id),
            sku TEXT NOT NULL, quantity INTEGER NOT NULL, unit_price INTEGER NOT NULL, line_total INTEGER NOT NULL);
        CREATE INDEX idx_orders_customer ON orders(customer_id);
        CREATE INDEX idx_lines_order ON order_lines(order_id);
    """)
    con.executemany("INSERT INTO customers VALUES (?,?,?,?,?)",
                    [(i, n, _email_for(n), c, t) for i, (n, c, t) in enumerate(CUSTOMERS, 1)])
    con.executemany("INSERT INTO orders VALUES (:id,:customer_id,:status,:order_date,:promised_date,:shipped_date,"
                    ":delivered_date,:carrier,:tracking_number,:total,:notes)", orders)
    con.executemany("INSERT INTO order_lines (order_id,sku,quantity,unit_price,line_total) "
                    "VALUES (:order_id,:sku,:quantity,:unit_price,:line_total)", lines)
    con.commit(); con.close()

    (DATA / "planted_mismatches.json").write_text(json.dumps(
        {"_note": "ANSWER KEY for Challenge 12. Never expose this file to the agent.",
         "today": TODAY.isoformat(), "mismatches": planted}, indent=2) + "\n")

    statuses = {}
    for o in orders:
        statuses[o["status"]] = statuses.get(o["status"], 0) + 1
    print(f"catalog.csv: {len(catalog)} products")
    print(f"orders.db:   {len(orders)} orders, {len(lines)} lines, {len(CUSTOMERS)} customers")
    print(f"             statuses: {dict(sorted(statuses.items()))}")
    print(f"planted_mismatches.json: {len(planted)} mismatches")


if __name__ == "__main__":
    write_all()
