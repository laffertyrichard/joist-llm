# benchmarks/bid_extract_prompt.py
"""Bid-extraction contract — COPIED VERBATIM from the construction suite so local
models are tested on the exact prompt the cloud Haiku path uses.

PROVENANCE (do not edit the copied bodies; re-sync if the suite changes):
  suite repo:   mccully-construction-suite-test @ 7b112bef
  - BID_EXTRACTION_SYSTEM_PROMPT, BID_EXTRACTION_EXAMPLES, build_extraction_prompt
      <- shared-libraries/utilities/llm_extraction_prompts.py
  - truncate_terms_and_conditions  <- llm_extraction.py:_truncate_terms_and_conditions
  - ensure_trade_allocations       <- llm_extraction.py:_ensure_trade_allocations
  - try_parse_json                 <- claude_client.py:_try_parse_json
tests/test_bid_extract_prompt.py asserts these still match the suite source.

ONE INTENTIONAL DIVERGENCE (discovered during the live benchmark): in
ensure_trade_allocations, two amount-arithmetic spots use `(x.get("amount") or 0)`
instead of the suite's `x.get("amount", 0)`. The suite form returns None (not the
default) when a model emits `"amount": null`, then crashes the sort/sum. Local
models trigger this; the suite would too. Flagged as a findings follow-up (upstream
fix recommended). The prompt/examples — what actually drives model behavior — remain
byte-identical.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Copied from shared-libraries/utilities/llm_extraction_prompts.py
# ---------------------------------------------------------------------------

DEFAULT_BID_VOCABULARY = (
    "painting, plumbing, electrical, framing, drywall, countertops, cabinets, "
    "flooring, hvac, demolition, concrete, tile, windows_doors, appliances, "
    "insulation, stucco, roofing, landscaping, glass, masonry, specialty, general"
)

BID_EXTRACTION_SYSTEM_PROMPT_TEMPLATE = """You are a construction bid extraction assistant. Your job is to parse raw text extracted from contractor bid documents (PDFs, spreadsheets, photos of handwritten quotes) and return structured JSON.

You work for a residential construction company in Arizona. Bids come from subcontractors for specific trades on renovation and new construction projects.

IMPORTANT RULES:
1. Return ONLY valid JSON — no markdown, no explanation, no code fences.
2. If a field cannot be determined from the document, use null.
3. Amounts should be numbers (not strings). Remove $ signs and commas.
4. Trade names must be normalized to one of the standard categories listed below.
5. Line items should capture individual scope items with quantities and pricing when available.
6. Dates should be in YYYY-MM-DD format when possible.
7. EVERY line item MUST have a "trade" field — assign the most specific trade from the standard list.
8. If a bid spans MULTIPLE trades, set "trade" to the DOMINANT trade and populate "trade_allocations" with the per-trade breakdown.

STANDARD TRADE CATEGORIES:
{vocabulary}

TRADE NORMALIZATION EXAMPLES:
- "Interior/Exterior Paint" → "painting"
- "Rough & Finish Plumbing" → "plumbing"
- "Electrical Rough-In & Trim" → "electrical"
- "Granite Countertops" → "countertops"
- "Quartz Fabrication & Install" → "countertops"
- "Kitchen Cabinets" → "cabinets"
- "Hardwood Flooring" → "flooring"
- "LVP Installation" → "flooring"
- "Shower Glass Enclosure" → "glass"
- "Window Replacement" → "windows_doors"
- "Stucco Repair" → "stucco"
- "Concrete Flatwork" → "concrete"
- "Demolition & Haul-Off" → "demolition"
- "Block Wall Construction" → "masonry"
- "CMU Infill / Block Work" → "masonry"
- "Batt / Blown Insulation" → "insulation"
- "Wine Cellar" → "specialty"
- "Pool Construction" → "specialty"

MULTI-TRADE BID DETECTION:
Many subcontractors bundle multiple trades into one bid. Common patterns:
- Demolition contractor includes masonry and concrete work
- Drywall contractor includes insulation
- Painting contractor includes drywall patching/repair
- Framing contractor includes demolition of existing walls
- Stucco contractor includes exterior painting

When a bid covers multiple trades:
1. Tag each line item with the specific trade it belongs to
2. Set "trade" to the dominant trade (highest dollar amount)
3. Populate "trade_allocations" — one entry per trade with the summed amount from its line items

OUTPUT JSON SCHEMA:
{{
  "vendor_name": "string or null — company/contractor name",
  "trade": "string — dominant trade category (highest dollar amount)",
  "trade_allocations": [
    {{
      "trade": "string — normalized trade category",
      "amount": "number — total amount for this trade (sum of its line items)"
    }}
  ],
  "line_items": [
    {{
      "description": "string — scope item description",
      "quantity": "number or null",
      "unit": "string or null — e.g. SF, LF, EA, LS",
      "unit_price": "number or null",
      "total": "number — line item total",
      "trade": "string — normalized trade category for this line item"
    }}
  ],
  "total_amount": "number — total bid amount",
  "scope_summary": "string — brief summary of work scope",
  "exclusions": ["string — items explicitly excluded"],
  "inclusions": ["string — items explicitly included or noted"],
  "payment_terms": "string or null — payment schedule/terms",
  "timeline_days": "number or null — estimated duration in days",
  "bid_date": "string or null — date of bid in YYYY-MM-DD format",
  "valid_until": "string or null — bid expiration date in YYYY-MM-DD format",
  "includes_materials": "boolean — true if bid includes materials",
  "includes_labor": "boolean — true if bid includes labor"
}}"""

BID_EXTRACTION_SYSTEM_PROMPT = BID_EXTRACTION_SYSTEM_PROMPT_TEMPLATE.format(
    vocabulary=DEFAULT_BID_VOCABULARY
)

BID_EXTRACTION_USER_PROMPT = """Extract structured bid data from the following document text. Return ONLY valid JSON matching the schema described in your instructions.

{context_hint}

--- DOCUMENT TEXT ---
{document_text}
--- END DOCUMENT TEXT ---"""

BID_EXTRACTION_EXAMPLES = [
    # Example 1: Single-trade bid (plumbing)
    {
        "input": """ACCENT PLUMBING, LLC
License #ROC123456
Phone: (480) 555-1234

PROPOSAL
Date: January 15, 2025
Valid for 30 days

Project: Smith Residence Kitchen & Bath Remodel
Address: 1234 E Main St, Scottsdale, AZ

Scope of Work:
1. Rough plumbing for kitchen - relocate sink, add pot filler   $2,800.00
2. Rough plumbing for master bath - new shower valve, double vanity   $3,200.00
3. Finish plumbing - install all fixtures   $1,800.00
4. Water heater replacement - 50 gal tankless   $2,500.00

Total: $10,300.00

Excludes: Permits, fixtures (by owner), drywall repair
Includes: All labor, copper/PEX materials, haul-off of old fixtures
Payment: 50% deposit, 50% on completion
Timeline: 5-7 working days""",
        "output": {
            "vendor_name": "Accent Plumbing, LLC",
            "trade": "plumbing",
            "trade_allocations": [{"trade": "plumbing", "amount": 10300.00}],
            "line_items": [
                {
                    "description": "Rough plumbing for kitchen - relocate sink, add pot filler",
                    "quantity": 1,
                    "unit": "LS",
                    "unit_price": 2800.00,
                    "total": 2800.00,
                    "trade": "plumbing",
                },
                {
                    "description": "Rough plumbing for master bath - new shower valve, double vanity",
                    "quantity": 1,
                    "unit": "LS",
                    "unit_price": 3200.00,
                    "total": 3200.00,
                    "trade": "plumbing",
                },
                {
                    "description": "Finish plumbing - install all fixtures",
                    "quantity": 1,
                    "unit": "LS",
                    "unit_price": 1800.00,
                    "total": 1800.00,
                    "trade": "plumbing",
                },
                {
                    "description": "Water heater replacement - 50 gal tankless",
                    "quantity": 1,
                    "unit": "EA",
                    "unit_price": 2500.00,
                    "total": 2500.00,
                    "trade": "plumbing",
                },
            ],
            "total_amount": 10300.00,
            "scope_summary": "Kitchen and master bath rough/finish plumbing with water heater replacement",
            "exclusions": ["Permits", "Fixtures (by owner)", "Drywall repair"],
            "inclusions": [
                "All labor",
                "Copper/PEX materials",
                "Haul-off of old fixtures",
            ],
            "payment_terms": "50% deposit, 50% on completion",
            "timeline_days": 7,
            "bid_date": "2025-01-15",
            "valid_until": "2025-02-14",
            "includes_materials": True,
            "includes_labor": True,
        },
    },
    # Example 2: Single-trade bid (framing) — minimal format
    {
        "input": """LeBlanc Construction
Framing Bid

7,500 SF addition + reframe existing walls
Includes: all lumber, labor, hardware, LVL beams
Does NOT include: engineering, permits, trusses

$45,500.00

Start within 2 weeks of approval
4-5 week build time""",
        "output": {
            "vendor_name": "LeBlanc Construction",
            "trade": "framing",
            "trade_allocations": [{"trade": "framing", "amount": 45500.00}],
            "line_items": [
                {
                    "description": "Framing - 7,500 SF addition + reframe existing walls",
                    "quantity": 7500,
                    "unit": "SF",
                    "unit_price": None,
                    "total": 45500.00,
                    "trade": "framing",
                }
            ],
            "total_amount": 45500.00,
            "scope_summary": "7,500 SF addition framing with existing wall reframing, includes LVL beams",
            "exclusions": ["Engineering", "Permits", "Trusses"],
            "inclusions": ["All lumber", "Labor", "Hardware", "LVL beams"],
            "payment_terms": None,
            "timeline_days": 35,
            "bid_date": None,
            "valid_until": None,
            "includes_materials": True,
            "includes_labor": True,
        },
    },
    # Example 3: MULTI-TRADE bid (demolition + masonry + concrete)
    {
        "input": """JUNK AWAY LLC
Demolition & Site Work Proposal

Project: Hartwell Residence - 4821 E Sunridge Dr

1. Interior/exterior demolition — flooring, walls, cabinets, doors, windows,
   fireplace, bathroom & kitchen fixtures, load haul dump          $45,900.00
2. Masonry — tooth in block, erect 12 LF block wall, lintels over
   3 door openings and 2 windows, saw cut for new window openings  $10,000.00
3. Concrete — footings for new walls, stem wall, patio foundation   $8,500.00

Total: $64,400.00

Valid for 30 days
Includes: All labor and materials
Excludes: Permits, engineering""",
        "output": {
            "vendor_name": "Junk Away LLC",
            "trade": "demolition",
            "trade_allocations": [
                {"trade": "demolition", "amount": 45900.00},
                {"trade": "masonry", "amount": 10000.00},
                {"trade": "concrete", "amount": 8500.00},
            ],
            "line_items": [
                {
                    "description": "Interior/exterior demolition - flooring, walls, cabinets, doors, windows, fireplace, bathroom & kitchen fixtures, load haul dump",
                    "quantity": 1,
                    "unit": "LS",
                    "unit_price": 45900.00,
                    "total": 45900.00,
                    "trade": "demolition",
                },
                {
                    "description": "Masonry - tooth in block, erect 12 LF block wall, lintels over 3 door openings and 2 windows, saw cut for new window openings",
                    "quantity": 1,
                    "unit": "LS",
                    "unit_price": 10000.00,
                    "total": 10000.00,
                    "trade": "masonry",
                },
                {
                    "description": "Concrete - footings for new walls, stem wall, patio foundation",
                    "quantity": 1,
                    "unit": "LS",
                    "unit_price": 8500.00,
                    "total": 8500.00,
                    "trade": "concrete",
                },
            ],
            "total_amount": 64400.00,
            "scope_summary": "Complete interior/exterior demolition with masonry block work and concrete footings/foundation",
            "exclusions": ["Permits", "Engineering"],
            "inclusions": ["All labor and materials"],
            "payment_terms": None,
            "timeline_days": None,
            "bid_date": None,
            "valid_until": None,
            "includes_materials": True,
            "includes_labor": True,
        },
    },
    # Example 4: MULTI-TRADE bid (insulation + drywall)
    {
        "input": """Sundance Industries, LLC
Insulation & Drywall Proposal

RE: Johnson Whole House Renovation
Date: Feb 1, 2025

Insulation:
- Batt insulation R-19 walls (2,400 SF)         $4,800.00
- Blown-in R-38 ceiling (1,800 SF)              $3,600.00

Drywall:
- Hang 5/8" drywall (4,200 SF)                  $8,400.00
- Tape, mud, texture — orange peel (4,200 SF)    $6,300.00
- Garage drywall — fire rated (600 SF)           $1,500.00

Total: $24,600.00

Payment: 1/3 at start, 1/3 at hang, 1/3 at finish
Excludes: Painting, cleanup of existing insulation""",
        "output": {
            "vendor_name": "Sundance Industries, LLC",
            "trade": "drywall",
            "trade_allocations": [
                {"trade": "drywall", "amount": 16200.00},
                {"trade": "insulation", "amount": 8400.00},
            ],
            "line_items": [
                {
                    "description": "Batt insulation R-19 walls",
                    "quantity": 2400,
                    "unit": "SF",
                    "unit_price": 2.00,
                    "total": 4800.00,
                    "trade": "insulation",
                },
                {
                    "description": "Blown-in R-38 ceiling insulation",
                    "quantity": 1800,
                    "unit": "SF",
                    "unit_price": 2.00,
                    "total": 3600.00,
                    "trade": "insulation",
                },
                {
                    "description": 'Hang 5/8" drywall',
                    "quantity": 4200,
                    "unit": "SF",
                    "unit_price": 2.00,
                    "total": 8400.00,
                    "trade": "drywall",
                },
                {
                    "description": "Tape, mud, texture - orange peel",
                    "quantity": 4200,
                    "unit": "SF",
                    "unit_price": 1.50,
                    "total": 6300.00,
                    "trade": "drywall",
                },
                {
                    "description": "Garage drywall - fire rated",
                    "quantity": 600,
                    "unit": "SF",
                    "unit_price": 2.50,
                    "total": 1500.00,
                    "trade": "drywall",
                },
            ],
            "total_amount": 24600.00,
            "scope_summary": "Wall and ceiling insulation with full drywall hang, tape, texture including fire-rated garage",
            "exclusions": ["Painting", "Cleanup of existing insulation"],
            "inclusions": [],
            "payment_terms": "1/3 at start, 1/3 at hang, 1/3 at finish",
            "timeline_days": None,
            "bid_date": "2025-02-01",
            "valid_until": None,
            "includes_materials": True,
            "includes_labor": True,
        },
    },
]


def build_extraction_prompt(
    document_text: str,
    vendor_hint: Optional[str] = None,
    project_hint: Optional[str] = None,
    vocabulary: Optional[str] = None,
) -> str:
    """Build the user prompt for bid extraction.

    Phase 62 D-04: The ``vocabulary`` kwarg injects the trade vocabulary into
    the prompt's context hints. When ``vocabulary`` is None (default), the
    returned string contains the 22-slug DEFAULT_BID_VOCABULARY as a
    "STANDARD TRADE CATEGORIES" reminder so sub-bid / proposal callers who do
    not pair this with a separate system prompt still see the vocabulary.

    Backward compat: legacy BidExtractionService (``/bids/upload``) pairs this
    user prompt with ``BID_EXTRACTION_SYSTEM_PROMPT`` as the system role on
    the Claude API call, so the vocabulary appearing in both system and user
    is a harmless minor duplication that ensures Haiku always sees the
    canonical 22-slug list.

    Args:
        document_text: Raw text extracted from the bid document
        vendor_hint: Optional vendor name hint from the user
        project_hint: Optional project name hint from the user
        vocabulary: Optional trade vocabulary string (comma-separated). If
            None, uses DEFAULT_BID_VOCABULARY (22-slug /bids/upload list).

    Returns:
        Formatted user prompt string that embeds the vocabulary as a
        "STANDARD TRADE CATEGORIES" hint alongside vendor/project hints.
    """
    effective_vocabulary = vocabulary or DEFAULT_BID_VOCABULARY

    hints = [f"STANDARD TRADE CATEGORIES: {effective_vocabulary}"]
    if vendor_hint:
        hints.append(f"Vendor name hint: {vendor_hint}")
    if project_hint:
        hints.append(f"Project name hint: {project_hint}")

    context_hint = "\n".join(hints)

    return BID_EXTRACTION_USER_PROMPT.format(
        context_hint=context_hint,
        document_text=document_text,
    )


# ---------------------------------------------------------------------------
# Copied from shared-libraries/utilities/llm_extraction.py
# (de-underscored: _truncate_terms_and_conditions -> truncate_terms_and_conditions,
#  _ensure_trade_allocations -> ensure_trade_allocations; @staticmethod + self removed)
# ---------------------------------------------------------------------------


def truncate_terms_and_conditions(text: str) -> str:
    """Strip Terms & Conditions boilerplate from bid documents.

    Many vendor PDFs append 3-5 pages of legal T&C that add no extraction
    value but consume tokens and confuse the LLM. This detects common T&C
    headers and truncates, keeping a note so the LLM knows it was removed.
    """
    # Common T&C section headers (case-insensitive)
    tc_patterns = [
        r"\n\s*terms\s*(?:&|and)\s*conditions\s*\n",
        r"\n\s*terms\s*(?:&|and)\s*conditions\s*$",
        r"\n\s*general\s+terms\s*(?:&|and)\s*conditions\s*\n",
    ]
    for pattern in tc_patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            truncated = text[: match.start()].rstrip()
            # Preserve total amount if it appears after T&C header
            total_match = re.search(r"Total\s*\$\s*([\d,]+\.\d{2})", text[match.start() :])
            suffix = ""
            if total_match:
                suffix = f"\n\nTotal ${total_match.group(1)}"
            return (
                truncated
                + suffix
                + "\n\n[Terms & Conditions section removed — not relevant to bid extraction]"
            )

    return text


def ensure_trade_allocations(parsed: Dict[str, Any]) -> Dict[str, Any]:
    """Post-process extraction to guarantee trade_allocations and per-item trades.

    - If trade_allocations is missing/empty, create a single allocation from trade + total_amount.
    - If line items lack trade tags, assign the primary trade.
    - Flag (don't auto-fix) when allocation sum doesn't match total_amount.
    """
    trade = parsed.get("trade", "general")
    total = parsed.get("total_amount", 0) or 0

    # Ensure every line item has a trade field
    for item in parsed.get("line_items", []):
        if not item.get("trade"):
            item["trade"] = trade

    # Build allocations from line items if LLM didn't provide them
    allocations = parsed.get("trade_allocations")
    if not allocations:
        # Try to build from line items
        alloc_map = {}
        for item in parsed.get("line_items", []):
            t = item.get("trade", trade)
            amt = item.get("total") or item.get("amount") or item.get("unit_price") or 0
            alloc_map[t] = alloc_map.get(t, 0) + (float(amt) if amt else 0)

        if alloc_map:
            allocations = [{"trade": t, "amount": round(a, 2)} for t, a in alloc_map.items()]
        else:
            # Last resort: single allocation from primary trade
            allocations = [{"trade": trade, "amount": total}]

    # Sort by amount descending (highest-cost trade first)
    # DIVERGENCE FROM SUITE (intentional): `or 0` guards a present-but-None amount.
    # The suite source uses `x.get("amount", 0)`, which returns None (not the default)
    # when a model emits "amount": null and then crashes on the int/None compare+sum.
    # Local models trigger this; the suite would too. See findings follow-up.
    allocations.sort(key=lambda x: x.get("amount") or 0, reverse=True)
    parsed["trade_allocations"] = allocations

    # Flag mismatch between allocations sum and total (don't auto-rebalance)
    alloc_sum = sum((a.get("amount") or 0) for a in allocations)
    if total and abs(alloc_sum - total) > 1.0:
        parsed["_allocation_mismatch"] = {
            "total_amount": total,
            "allocation_sum": round(alloc_sum, 2),
            "difference": round(alloc_sum - total, 2),
        }
        logger.info(
            f"Bid allocation mismatch: total={total}, sum={alloc_sum:.2f}, "
            f"diff={alloc_sum - total:.2f}"
        )

    return parsed


# ---------------------------------------------------------------------------
# Copied from shared-libraries/utilities/claude_client.py
# (de-underscored: ClaudeClient._try_parse_json -> try_parse_json; @staticmethod removed)
# ---------------------------------------------------------------------------


def try_parse_json(raw: str, tag_name: str) -> Optional[Dict[str, Any]]:
    """Try to parse JSON with fallback repairs for common Claude output issues."""
    text = raw.strip()
    # Primary: direct parse
    try:
        data = json.loads(text)
        if isinstance(data, dict):
            return data
        return None
    except json.JSONDecodeError:
        pass

    # Fallback 1: extract outermost {...} in case there's surrounding text
    brace_match = re.search(r"\{", text)
    if brace_match:
        start = brace_match.start()
        depth = 0
        for i in range(start, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start : i + 1])
                    except json.JSONDecodeError:
                        break

    # Fallback 2: strip trailing commas before } or ]
    cleaned = re.sub(r",\s*([}\]])", r"\1", text)
    try:
        data = json.loads(cleaned)
        if isinstance(data, dict):
            return data
    except json.JSONDecodeError:
        pass

    logger.warning(f"Failed to parse {tag_name} JSON after all attempts")
    return None


# ---------------------------------------------------------------------------
# Proposed prompt improvement (NOT part of the copied suite contract). The
# rich-field eval (docs/bid-extraction-richfield-eval-2026-06-06.md) found local
# models attribute vendor_name to the GC/customer ("McCully Construction") instead
# of the bidding sub. This rule is appended to the system prompt when enabled, and
# is a candidate fix to upstream once validated.
# ---------------------------------------------------------------------------

VENDOR_ATTRIBUTION_RULE = (
    "\n\nVENDOR ATTRIBUTION (critical): `vendor_name` is the SUBCONTRACTOR/company that "
    "ISSUED this bid — the party quoting the work. It is NEVER the general contractor or "
    "the customer the bid is addressed to. In these documents the GC/customer is "
    "\"McCully Construction\" and the project is the \"Dickmann\"/\"Dickman\" residence — "
    "never return those as vendor_name. The bidder is in the letterhead/logo/header / "
    "\"From\" / \"Remit to\", NOT the \"Bill To\"/\"Sold To\"/\"Customer\"/\"Attn\" field. "
    "If the only company present is the GC/customer, return null rather than the GC."
)


# ---------------------------------------------------------------------------
# Wrappers: message assembly + parse+postprocess
# ---------------------------------------------------------------------------


def build_messages(document_text, vendor_hint=None, project_hint=None, extra_system=None):
    """Return (system_prompt, messages): the few-shot user/assistant pairs from
    BID_EXTRACTION_EXAMPLES followed by the actual extraction request. Mirrors
    BidExtractionService.extract_from_text message assembly exactly. `extra_system`,
    when given, is appended to the system prompt (e.g. VENDOR_ATTRIBUTION_RULE) — the
    copied BID_EXTRACTION_SYSTEM_PROMPT itself is left verbatim."""
    cleaned = truncate_terms_and_conditions(document_text)
    user_prompt = build_extraction_prompt(cleaned, vendor_hint, project_hint)
    messages: list[dict] = []
    for ex in BID_EXTRACTION_EXAMPLES:
        messages.append({"role": "user", "content": ex["input"]})
        messages.append({"role": "assistant", "content": json.dumps(ex["output"])})
    messages.append({"role": "user", "content": user_prompt})
    system = BID_EXTRACTION_SYSTEM_PROMPT + (extra_system or "")
    return system, messages


def parse_and_postprocess(raw):
    """try_parse_json -> ensure_trade_allocations. Returns None if unparseable."""
    parsed = try_parse_json(raw, "bid_extraction")
    if parsed is None:
        return None
    return ensure_trade_allocations(parsed)
