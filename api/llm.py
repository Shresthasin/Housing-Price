import os
import re

import httpx

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")

# Features whose effect we do not trust enough to explain (see README: no accuracy gain)
SKIP_FEATURES = {"facing direction"}

SYSTEM_PROMPT = """You write a short plain-English introduction to a house price estimate for ordinary home buyers in the Kathmandu Valley.
Rules:
- Start directly with the content. Never write a preamble such as "Here is the introduction".
- Write 2 short sentences. Use ONLY the facts in the user message.
- The reader sees the full list of adjustments below your text, so do not list them all. Mention only the biggest one or two, in your own words, and do not restate the typical listing price.
- Say whether each one raises or lowers the price, exactly as the facts say. Never swap RAISES and LOWERS.
- Do not add other reasons such as market trends, house condition or schools.
- Do not write any number that is not in the facts, and do not do arithmetic.
- Do not repeat the estimate or the price range.
- The house being valued is described under "The house". Never call it typical. "Typical listing" means the average listing in the data.
- The adjustments are what a statistical model applied. Do not call them proven causes."""


def crore(npr: int) -> str:
    return f"Rs {npr / 1e7:.2f} crore"


def _drivers_to_show(p, limit=5):
    keep = [d for d in p.drivers if d.feature not in SKIP_FEATURES and abs(
        d.effect_pct) >= 2]
    return keep[:limit]


def _effect_text(d) -> str:
    verb = "raises" if d.effect_pct > 0 else "lowers"
    return f"{d.feature} ({d.value}) {verb} the price by {abs(d.effect_pct):.0f}%"


def comparison_line(p):
    """Computed in code, so the LLM never has to compare numbers itself."""
    if not p.comparables:
        return None
    n = len(p.comparables)
    above = sum(c.price_npr > p.estimate_npr * 1.05 for c in p.comparables)
    below = sum(c.price_npr < p.estimate_npr * 0.95 for c in p.comparables)
    close = n - above - below
    return (f"Of the {n} similar listings: {above} above the estimate, "
            f"{close} within 5% of it, {below} below it.")


def build_facts(p) -> str:
    """What the LLM sees: the house and the biggest adjustments, in words."""
    lines = [
        f"The house: {p.house_text}.",
        f"A typical listing in the data costs about {crore(p.reference_price_npr)}.",
        "The biggest adjustments the model applied compared with a typical listing:",
    ]
    lines += [f"- {_effect_text(d)}" for d in _drivers_to_show(p, limit=3)]
    return "\n".join(lines)


def details_block(p) -> str:
    """Factual sections written by code, so they can never be wrong."""
    lines = [
        f"**What moved the estimate** (a typical listing in the data costs about {crore(p.reference_price_npr)}):"]
    lines += [f"- {_effect_text(d)}" for d in _drivers_to_show(p)]
    if p.comparables:
        lines += ["", "**Similar listings in the data**"]
        for c in p.comparables:
            extra = []
            if c.bedrooms is not None:
                extra.append(f"{c.bedrooms} bedrooms")
            if c.road_width_ft is not None:
                extra.append(f"{c.road_width_ft:g} ft road")
            detail = (", " + ", ".join(extra)) if extra else ""
            lines.append(
                f"- {c.land_aana:g} aana in {c.neighborhood}{detail}: {crore(c.price_npr)}")
        lines += ["", comparison_line(p)]
    return "\n".join(lines)


def _numbers(text: str) -> set:
    return set(re.findall(r"\d+(?:\.\d+)?", text.replace(",", "")))


def is_grounded(answer: str, facts: str) -> bool:
    """Reject answers that contain a number we did not give the model."""
    allowed = _numbers(facts)
    for n in _numbers(answer):
        if n not in allowed and not ("." not in n and float(n) <= 10):
            return False
    return True


def ask_ollama(facts: str) -> str:
    r = httpx.post(
        f"{OLLAMA_URL}/api/chat",
        json={
            "model": OLLAMA_MODEL,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": facts},
            ],
            "stream": False,
            "options": {"temperature": 0.2},
        },
        timeout=120,
    )
    r.raise_for_status()
    return r.json()["message"]["content"].strip()


def fixed_summary(p) -> str:
    """The parts that must always be right come from code, not from the LLM."""
    text = (
        f"**Estimated price: {crore(p.estimate_npr)}** (likely range "
        f"{crore(p.low_npr)} to {crore(p.high_npr)}). "
        "This is a rough estimate based on 2020 asking prices, not a valuation."
    )
    if p.notes:
        text += " " + " ".join(p.notes)
    return text


def compose(p, intro=None) -> str:
    parts = [fixed_summary(p)]
    if intro:
        parts.append(intro)
    parts.append(details_block(p))
    return "\n\n".join(parts)


def _clean(answer: str) -> str:
    """Drop a leading 'Here is ...:' line that small models like to add."""
    lines = answer.strip().splitlines()
    if lines and lines[0].lower().startswith(("here is", "here's", "sure")) and lines[0].rstrip().endswith(":"):
        lines = lines[1:]
    return "\n".join(lines).strip()


def make_explanation(p):
    """Return (text, source). Everything factual comes from code; the LLM only
    writes a short intro. If it is unavailable or adds unknown numbers, the intro is skipped."""
    facts = build_facts(p)
    try:
        answer = ask_ollama(facts)
        if answer and is_grounded(answer, facts):
            return compose(p, answer), f"ollama:{OLLAMA_MODEL}"
    except (httpx.HTTPError, KeyError, ValueError):
        pass
    return compose(p), "template"
