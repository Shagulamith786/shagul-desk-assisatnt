"""Challenge 4 Break it: "how good is your retrieval, as a number?"

A quick, hand-written spot check, not a proper golden set (that is Ch05's job). Each question names
the document(s) that hold the answer. Reports hit@1 and hit@4 at document level, because with
500-token chunks almost every policy is a single chunk.

Run: python scripts/ch04_retrieval_spotcheck.py
"""

from desk.rag import RetrievalConfig, Retriever

QUESTIONS = [
    ("What is the warranty period for pumps?", {"warranty.md"}),
    ("How long do I have to return an opened item?", {"returns-policy-2025.md"}),
    ("What discount applies to 340 units of one SKU?", {"bulk-pricing.md"}),
    ("Which carrier has the longest transit time?", {"shipping-and-delivery.md"}),
    ("Can epoxy adhesive be shipped by air?", {"hazardous-goods.md"}),
    ("Who must approve a refund of 8,000 rupees?", {"refunds-and-approvals.md"}),
    ("Can a new customer pay 30 days after delivery?", {"credit-terms.md"}),
    ("The hose arrived with a deep cut. What should we do?", {"damaged-goods-claims.md"}),
    ("Can I cancel an order after it has shipped?", {"order-cancellation.md"}),
    ("How quickly must we reply to a customer complaint?", {"customer-communication.md"}),
    ("Can we share a customer's order history with another company?", {"data-privacy.md"}),
    ("What compensation do we give when an order is late by a week?", {"shipping-and-delivery.md"}),
    ("Is there a restocking fee?", {"returns-policy-2025.md"}),
    ("What credit limit can a gold customer get?", {"credit-terms.md"}),
    ("MS-VLV-0200", set()),  # not in the policies at all: any hit is noise
]


def main() -> None:
    k = 4
    retriever = Retriever(RetrievalConfig.naive(k))  # the Ch04 pipeline this script measured
    hit1 = hitk = rr = 0
    scored = [q for q in QUESTIONS if q[1]]
    print(f"{'question':<62} {'top-1 doc':<28} score  rank")
    for q, want in QUESTIONS:
        hits = retriever.search(q).hits
        docs = [h.chunk.source for h in hits]
        rank = next((i for i, d in enumerate(docs, 1) if d in want), None)
        if want:
            hit1 += rank == 1
            hitk += rank is not None
            rr += 1 / rank if rank else 0
        print(f"{q[:61]:<62} {docs[0]:<28} {hits[0].score:.3f}  {rank or ('-' if want else 'n/a')}")
    n = len(scored)
    print(f"\nhit@1 {hit1}/{n} = {hit1 / n:.2f} | hit@{k} {hitk}/{n} = {hitk / n:.2f} | MRR@{k} {rr / n:.2f}")


if __name__ == "__main__":
    main()
