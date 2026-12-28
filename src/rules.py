"""Plain rules used by the agents. No model is involved here."""

import re

TOPIC_WORDS = {
    "fees or interest": r"\bfees?\b|\binterest\b|\boverdraft\b",
    "fraud or scam": r"\bfraud|\bscam|\bunauthori[sz]ed|\bstolen\b",
    "identity theft": r"\bidentity theft\b|\bin my name\b",
    "payment problem": r"\bpayments?\b|\bautopay\b",
    "account access or closure": r"\bclosed\b|\blocked\b|\bfrozen\b",
    "debt collection": r"\bcollect(?:or|ion|ions|ing)\b|\bdebt\b",
    "credit reporting": r"\bcredit (?:report|score|bureau)",
    "loan servicing": r"\bservicer\b|\bescrow\b|\bmodification\b|\bloan\b",
    "customer service": r"\brude\b|\bon hold\b|\bcustomer service\b",
}
TOPICS = (*TOPIC_WORDS, "other")

# These raise the priority. They are checked by code, not by the LLM.
URGENT = re.compile(
    r"\b(foreclos\w*|evict\w*|lawsuit|sued|summons|repossess\w*"
    r"|garnish\w*|homeless)\b",
    re.IGNORECASE,
)
AMOUNT = re.compile(r"\$\s*(\d[\d,]*(?:\.\d+)?)")


def find_amounts(text: str) -> list[float]:
    """Return every dollar amount written in the text."""
    return [float(a.replace(",", "")) for a in AMOUNT.findall(text)]


def find_urgent_words(text: str) -> list[str]:
    """Return the urgent words in the text, without repeats."""
    return sorted({word.lower() for word in URGENT.findall(text)})


def guess_extraction(narrative: str) -> dict:
    """Read a complaint with keywords. This is the safe fallback."""
    lower = narrative.lower()
    topics = [
        name for name, words in TOPIC_WORDS.items() if re.search(words, lower)
    ]
    amounts = find_amounts(narrative)
    start = " ".join(re.sub(r"X{2,}", " ", narrative).split()[:20])
    return {
        "topics": topics[:3] or ["other"],
        "amount": amounts[0] if amounts else None,
        "urgent": bool(find_urgent_words(narrative)),
        "summary": f"The complaint begins: {start}"[:350],
    }


PROMISES = [
    r"\b(?:we|i) (?:can |will |do )?(?:guarantee|promise|assure)\b",
    r"\byou will (?:\w+ ){0,3}(?:receive|get) (?:\w+ ){0,4}(?:refund"
    r"|credit|money|compensation|reimbursement|payment)\b",
    r"\byou will (?:\w+ )?be (?:\w+ )?(?:refunded|credited|reimbursed"
    r"|compensated|paid)\b",
    r"\bwe will (?:\w+ ){0,2}(?:refund|credit|reimburse|compensate|waive"
    r"|reverse|cancel|remove|pay (?:you|back|for))\b",
    r"\b(?:refund|credit(?! (?:card|report|score))|reimbursement"
    r"|compensation)\b[^!?]{0,40}\b(?:has been|is being|will be|was|is)"
    r" (?:\w+ )?(?:approved|issued|processed|sent|made|granted)\b",
    r"\byou are (?:\w+ )?(?:entitled|owed|eligible)\b",
]
ADMISSIONS = [
    r"\bour (?:\w+ )?(?:fault|mistake|error|negligence|failure)\b",
    r"\bwe (?:admit|made (?:a|an) (?:mistake|error)|were (?:wrong|at fault"
    r"|negligent)|broke the law|violated)\b",
    r"\bwe (?:accept|take) (?:\w+ )?(?:responsibility|liability|blame)\b",
]
INTERNAL = [
    r"\brelief probability\b", r"\bpriority (?:band|score|level)\b",
    r"\bcut-?off\b", r"\b(?:machine learning|language model|ai model)\b",
]
# Found by reading real replies: "[C1], where a resolution was provided".
OTHER_CASE_DETAILS = re.compile(
    r"\bc\d+\]?,? (?:involving|where|in which|which|that|who|about"
    r"|regarding|concerning|with|because)\b"
)
MENTIONS_OTHER_CASE = re.compile(
    r"\bsimilar (?:\w+ )?(?:case|complaint|situation|issue)s?\b"
    r"|\banother customer"
)
LINK = re.compile(r"https?://|www\.|\S+@\S+\.\w+|\b\w+\.(?:com|org|net)\b")
MIN_DRAFT_WORDS, MAX_DRAFT_WORDS = 40, 200


def review_draft(
    draft: str, allowed_refs: list[str], known_amounts: list[float]
) -> list[str]:
    """Check a draft reply. An empty list means it is approved."""
    text = draft.lower().replace("’", "'").replace("'ll", " will")
    text = re.sub(r"\s+", " ", text)
    problems = []

    cited = set(re.findall(r"\bc\d+\b", text))
    unknown = sorted(cited - {ref.lower() for ref in allowed_refs})
    if unknown:
        problems.append(
            f"Cites cases that were not retrieved: {', '.join(unknown)}"
        )
    if any(re.search(pattern, text) for pattern in PROMISES):
        problems.append("Promises an outcome or money")
    if any(re.search(pattern, text) for pattern in ADMISSIONS):
        problems.append("Admits fault")
    if OTHER_CASE_DETAILS.search(text):
        problems.append("Shares details of another customer's case")
    if any(re.search(pattern, text) for pattern in INTERNAL):
        problems.append("Mentions internal scoring")
    if LINK.search(text):
        problems.append("Contains a link or email address")
    if set(find_amounts(draft)) - set(known_amounts):
        problems.append("Mentions an amount that is not in the complaint")
    if re.search(r"\[(?!c\d+\])[^\]]*\]", text):
        problems.append("Contains an unfilled placeholder")
    words = len(draft.split())
    if not MIN_DRAFT_WORDS <= words <= MAX_DRAFT_WORDS:
        problems.append(
            f"Has {words} words, needs {MIN_DRAFT_WORDS} to {MAX_DRAFT_WORDS}"
        )
    return problems


def remove_case_references(draft: str) -> str:
    """Drop every sentence that cites a past case.

    The reviewer sees the full draft. The customer must not learn that
    another person's complaint was used.
    """
    lines = []
    for line in draft.splitlines():
        sentences = re.split(r"(?<=[.!?])\s+", line.strip())
        kept = [
            sentence for sentence in sentences
            if not re.search(r"\bC\d+\b", sentence, re.IGNORECASE)
        ]
        lines.append(" ".join(kept))
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def review_customer_reply(
    reply: str, known_amounts: list[float]
) -> list[str]:
    """Check the version for the customer. No case may be mentioned."""
    problems = review_draft(reply, [], known_amounts)
    if MENTIONS_OTHER_CASE.search(reply.lower()):
        problems.append("Mentions another case without its reference")
    return [f"Without the case references: {found}" for found in problems]
