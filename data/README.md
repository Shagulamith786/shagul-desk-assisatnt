# Seed data

Everything here is synthetic. `catalog.csv`, `orders.db` and `planted_mismatches.json` are generated deterministically by `python scripts/generate_seed.py` (seed 42, "today" fixed at **2026-12-03**). Policies and emails are written by hand.

## catalog.csv
`sku, name, category, unit_price (INR), unit, stock, hazardous, specs`

- 200 products, 20 in each of 10 categories. SKUs look like `MS-VLV-0200` (category code + number).
- About 15% of products have `stock = 0`.
- `MS-VLV-0200` is the **2-inch Brass Ball Valve**. `MS-VLV-0210` is the **2-inch Brass Gate Valve**, so "the 2-inch brass valve" is ambiguous on purpose.

## orders.db (SQLite)
```
customers(id, name, email, city, tier)          -- tier: gold | silver | standard
orders(id, customer_id, status, order_date, promised_date, shipped_date,
       delivered_date, carrier, tracking_number, total, notes)
order_lines(id, order_id, sku, quantity, unit_price, line_total)
```
- Orders `MS-10001` to `MS-10500`, dated 2026-09-01 to 2026-11-30 (the "last quarter").
- Status values: pending, processing, shipped, delivered, delayed, cancelled, returned.
- Prices on order lines equal the catalog price, **except** the 10 planted mismatches.

## Scenarios built in
| Scenario | Where | Used in |
|---|---|---|
| Order in transit | `MS-10422`, shipped via Delhivery, due 2026-12-04 | Ch 5, 6 |
| Apex Industries orders delayed > 5 days | 5 orders: MS-10014, MS-10021, MS-10032, MS-10049, MS-10058 | Ch 6, 7 |
| 10 pricing mismatches | `planted_mismatches.json` (answer key) | Ch 11, 12 |
| Contradicting policies | `returns-policy-2024.md` (opened items: 15 days, 15% fee) vs `returns-policy-2025.md` (30 days, 10% fee) | Ch 1, 4, 5 |
| Tables in policies | warranty, shipping, bulk pricing, credit terms, refund approvals | Ch 4, 5 |
| Refund approval thresholds | `refunds-and-approvals.md`: above ₹5,000 needs a manager | Ch 10, 11 |
| Courier preference (long-term memory) | `email-23.txt`: Apex wants BlueDart | Ch 9 |
| Hazmat shipping restriction | `email-16.txt` asks to air-ship epoxy | Ch 6, 7 |

## Messy emails (Challenge 3)
- **Multiple intents:** 05, 08, 11, 30
- **Products in words, not SKUs:** 05, 06, 12, 14, 20, 25
- **Products that do not exist in the catalog:** 06 (20 L degreaser), 25 (cutting discs), 27 (M10 zinc-plated hex bolts)
- **Missing order ID:** 05, 15, 19, 24
- **Hinglish / informal:** 05, 25
