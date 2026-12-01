"""
FIT5196 Data Wrangling - Semester 2, 2026
Assessment 1 - Group018

Group018_text_functions.py
--------------------------
Reusable, side-effect-free text-processing functions for the bounded narrative
fields of the Group018 historical data set.

Design notes
------------
* Structured parsing (json / xml.etree) is done in the solution notebook.  The
  functions in this module operate ONLY on already-extracted narrative strings,
  which is where regular expressions are legitimately assessed.
* No file I/O, no network access, no row-specific lookups and no global mutable
  state: every function is a pure function of its single argument, so the
  private test harness can import and call them in any order.
* The literal string ``"NaN"`` (exactly this casing) is the prescribed sentinel
  for "no value remains after processing".

Public API (names and arities are fixed by the specification)
------------------------------------------------------------
    clean_narrative_text(value)
    extract_order_reference(value)
    extract_product_sku(value)
    extract_promo_code(value)
    build_latin_analysis(value)
    contains_non_latin_script(value)
"""

from __future__ import annotations

import html
import re
import unicodedata

__all__ = [
    "clean_narrative_text",
    "extract_order_reference",
    "extract_product_sku",
    "extract_promo_code",
    "build_latin_analysis",
    "contains_non_latin_script",
]

# ---------------------------------------------------------------------------
# 0.  Shared constants
# ---------------------------------------------------------------------------

#: Prescribed missing-value sentinel for the target contract.
NAN_SENTINEL = "NaN"

# ---------------------------------------------------------------------------
# 1.  Compiled patterns
#
#     All patterns are compiled once at import time so that repeated calls over
#     several thousand rows stay cheap.
# ---------------------------------------------------------------------------

# --- 1.1  HTML / XML-like markup -------------------------------------------
# The narrative fields carry presentation markup such as <p>, <div>,
# <section class="customer-review"> and self-closing <br />.  Attributes may
# contain quoted text, but never an unescaped '>' in this data set.
_TAG_RE = re.compile(r"<[^<>]{0,400}>")

# --- 1.2  Published removable markers ---------------------------------------
# Only the markers published in the assignment brief / README are removable.
# Any other bracketed customer wording (e.g. "[NOTE] ...") must be preserved.
_MARKER_RE = re.compile(
    r"""
    \[\s*SYSTEM\s*\]                      # [SYSTEM]
  | \[\s*CATALOGUE\s*\]                   # [CATALOGUE]
  | \[\s*VERIFIED_PURCHASE\s*\]           # [VERIFIED_PURCHASE]
  | \[\s*SOURCE\s*:[^\]]{0,80}\]          # [SOURCE: mobile-app \u00a9]
  | \[\s*RATING\s*:\s*[1-5]\s*/\s*5\s*\]  # [RATING: 4/5]  (valid ratings only)
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Exact social / support tokens published in the brief.  Bounded so that
# "#verified-buyers" or "@store_support_team" are NOT stripped.
_SOCIAL_RE = re.compile(
    r"(?<![0-9A-Za-z_])(?:\#verified-buyer|@store_support)(?![0-9A-Za-z_-])",
    re.IGNORECASE,
)

# --- 1.3  Reference / SKU / promotion tokens --------------------------------
# Bounded so that near-matches are rejected:
#   * a reference must not be glued to another alphanumeric character
#   * a reference carries EXACTLY six digits ("HORD12345" / "HORD1234567" fail)
_ORDER_REF_RE = re.compile(
    r"(?<![0-9A-Za-z_])([HC]ORD[0-9]{6})(?![0-9A-Za-z_])",
    re.IGNORECASE,
)

# A SKU is "SKU-" plus one or more ASCII letters/digits.  The trailing boundary
# also excludes '-' so that "SKU-ABC123-extra" is rejected outright rather than
# silently truncated to a valid-looking prefix.
_PRODUCT_SKU_RE = re.compile(
    r"(?<![0-9A-Za-z_-])(SKU-[0-9A-Za-z]+)(?![0-9A-Za-z_-])",
    re.IGNORECASE,
)

# A promotion code is B1SAVE- .. B5SAVE- plus exactly two digits.
_PROMO_CODE_RE = re.compile(
    r"(?<![0-9A-Za-z_-])(B[1-5]SAVE-[0-9]{2})(?![0-9A-Za-z_-])",
    re.IGNORECASE,
)

# --- 1.4  Complete wrappers that must disappear from cleaned narrative -------
# The reference wrapper appears with several separators in the sources:
#   "Reference: HORD001369 SKU: SKU-CAN00237"
#   "Reference: HORD003470 | SKU: SKU-CAN00509"
#   "Reference: HORD003536 / SKU: SKU-VEL00558"
#   "Reference: HORD002754; SKU: SKU-VEL00302"
#   "Reference: HORD000369\nSKU: SKU-CAN00199"
#   "Reference: HORD001234\tSKU: SKU-CAN00199"
_REFERENCE_WRAPPER_RE = re.compile(
    r"""
    (?<![0-9A-Za-z])
    Reference \s* : \s* [HC]ORD[0-9]{6}
    (?: \s* [|/;,:\-\u2013\u2014]? \s*
        SKU \s* : \s* SKU-[0-9A-Za-z]+ )?
    (?![0-9A-Za-z])
    """,
    re.IGNORECASE | re.VERBOSE,
)

# A labelled SKU that was not consumed by the wrapper above.
_SKU_LABEL_RE = re.compile(
    r"(?<![0-9A-Za-z])SKU\s*:\s*SKU-[0-9A-Za-z]+(?![0-9A-Za-z-])",
    re.IGNORECASE,
)

# "PROMO: B3SAVE-24" -- the label and its code are removed together.
_PROMO_WRAPPER_RE = re.compile(
    r"(?<![0-9A-Za-z])PROMO\s*:\s*(?:B[1-5]SAVE-[0-9]{2})?(?![0-9A-Za-z-])",
    re.IGNORECASE,
)

# --- 1.5  URLs ---------------------------------------------------------------
_URL_RE = re.compile(
    r"(?:(?:https?|ftp)://|www\.)[^\s<>\"']+",
    re.IGNORECASE,
)

# --- 1.6  Emoji and invisible formatting characters --------------------------
# Covers the pictographic planes plus the legacy symbol code points that are
# rendered as emoji (\u00a9, \u00ae, \u2122, \u2705, \u2728, \u2b50, \U0001f4e6, \U0001f60a, \U0001f4ac all occur in this data set),
# together with variation selectors, zero-width joiners and skin-tone
# modifiers so that composed sequences are removed cleanly.
_EMOJI_RE = re.compile(
    "["
    "\U0001F000-\U0001FAFF"   # pictographs, transport, symbols, flags, extended-A
    "\U0001F1E6-\U0001F1FF"   # regional indicator symbols
    "\u2190-\u21ff"           # arrows
    "\u2300-\u23ff"           # miscellaneous technical (\u231a, \u23f0, ...)
    "\u2460-\u24ff"           # enclosed alphanumerics
    "\u25a0-\u27bf"           # geometric shapes, misc symbols, dingbats (\u2705, \u2728)
    "\u2b00-\u2bff"           # additional arrows/shapes (\u2b50)
    "\u2900-\u297f"           # supplemental arrows
    "\u2122\u2139\u00a9\u00ae"  # \u2122, \u2139, \u00a9, \u00ae
    "\u3030\u303d\u3297\u3299"
    "\u2049\u203c"
    "\ufe00-\ufe0f"           # variation selectors
    "\U0001F3FB-\U0001F3FF"   # skin-tone modifiers
    "\u200d"                  # zero-width joiner
    "]+"
)

# Invisible / formatting code points (Cf) such as the soft hyphen U+00AD.
_INVISIBLE_RE = re.compile(r"[\u00ad\u200b\u200c\u200e\u200f\ufeff]")

# --- 1.7  Whitespace ---------------------------------------------------------
_WHITESPACE_RE = re.compile(r"\s+")

# --- 1.8  Latin-script analysis ---------------------------------------------
# Non-ASCII punctuation that is typographic rather than script-specific and is
# therefore retained by the Latin analysis.
_LATIN_SAFE_PUNCTUATION = set("\u2018\u2019\u201c\u201d\u2013\u2014\u2026\u00ab\u00bb\u00a1\u00bf")

#: The published rule retains Latin-script letters *and* the applicable digits
#: and punctuation of the cleaned text.  Set this to ``False`` for the stricter
#: reading in which only Latin letters (and the spaces between them) survive.
#: The public test cases pass under either setting; this constant makes the
#: assumption explicit and reversible in one place.
LATIN_ANALYSIS_KEEP_DIGITS_AND_PUNCTUATION = True


# ---------------------------------------------------------------------------
# 2.  Small private helpers
# ---------------------------------------------------------------------------

def _to_text(value):
    """Coerce an incoming value to a normalised ``str``, or ``None``.

    Returns ``None`` for ``None``, for float NaN, and for values that carry no
    characters at all.  Everything else is returned as an NFC-normalised
    string with HTML entities decoded.
    """
    if value is None:
        return None
    # float('nan') is the only value that is not equal to itself.
    if isinstance(value, float) and value != value:
        return None
    if not isinstance(value, str):
        value = str(value)
    if value == "":
        return None
    # Decode entities (a second pass catches doubly-encoded sources such as
    # "&amp;nbsp;"), then normalise to composed form so that "e" + U+0301 and
    # U+00E9 compare equal downstream.
    text = html.unescape(value)
    if "&" in text:
        text = html.unescape(text)
    text = unicodedata.normalize("NFC", text)
    text = _INVISIBLE_RE.sub("", text)
    # U+00A0 (from &nbsp;) and friends are whitespace for our purposes.
    text = text.replace("\u00a0", " ")
    return text


def _is_sentinel(text):
    """True when the incoming text is already the prescribed NaN sentinel."""
    return text is not None and text.strip().casefold() == "nan"


def _collapse(text):
    """Collapse every whitespace run to a single space and trim the ends."""
    return _WHITESPACE_RE.sub(" ", text).strip()


def _is_latin_letter(char):
    """True when ``char`` is an alphabetic character in the Latin script."""
    if not char.isalpha():
        return False
    try:
        return unicodedata.name(char).startswith("LATIN")
    except ValueError:          # unnamed code point
        return False


def _first_match(pattern, value):
    """Return the first bounded match of ``pattern`` in ``value``, upper-cased.

    Returns the ``"NaN"`` sentinel when the value is missing or no bounded
    match exists.
    """
    text = _to_text(value)
    if text is None or _is_sentinel(text):
        return NAN_SENTINEL
    match = pattern.search(text)
    if match is None:
        return NAN_SENTINEL
    return match.group(1).upper()


# ---------------------------------------------------------------------------
# 3.  Public functions
# ---------------------------------------------------------------------------

def clean_narrative_text(value):
    """Accept None or a string; return cleaned text or the string 'NaN'.

    Cleaning pipeline (order matters):

    1. decode HTML entities and apply Unicode NFC normalisation;
    2. remove HTML/XML-like tags;
    3. remove complete review reference wrappers
       ("Reference: HORD123456 | SKU: SKU-ABC123") and the "PROMO:" wrapper
       together with its code -- these are machine annotations, not narrative;
    4. remove URLs;
    5. remove the published system/catalogue/social markers;
    6. remove emoji and invisible formatting characters;
    7. collapse repeated whitespace and lower-case the result.

    Multilingual content is preserved: only the machine annotations listed in
    the brief are removed, never the customer's own words.  Bracketed wording
    that is not a published marker (for example "[NOTE] ...") is kept.

    Returns the literal string ``"NaN"`` when nothing human-readable remains.
    """
    text = _to_text(value)
    if text is None:
        return NAN_SENTINEL
    if _is_sentinel(text):
        return NAN_SENTINEL

    # 4. markup
    text = _TAG_RE.sub(" ", text)

    # 5. published markers, social tokens, URLs and emoji
    text = _MARKER_RE.sub(" ", text)
    text = _SOCIAL_RE.sub(" ", text)
    text = _URL_RE.sub(" ", text)
    text = _EMOJI_RE.sub(" ", text)
    text = _INVISIBLE_RE.sub(" ", text)

    # 6. reference/SKU/promo wrappers
    text = _REFERENCE_WRAPPER_RE.sub(" ", text)
    text = _SKU_LABEL_RE.sub(" ", text)

    # 7. promo wrapper
    text = _PROMO_WRAPPER_RE.sub(" ", text)

    # 8. whitespace and case
    text = _collapse(text).lower()

    return text if text else NAN_SENTINEL


def extract_order_reference(value):
    """Accept None or a string; return the upper-case reference or 'NaN'.

    A valid order reference is ``HORD`` or ``CORD`` followed by exactly six
    digits, and must not be glued to another alphanumeric character on either
    side.  Matching is case-insensitive; the returned reference is upper-cased.
    Near-misses such as ``XHORD1234567`` or ``HORD12345`` return ``"NaN"``.
    """
    return _first_match(_ORDER_REF_RE, value)


def extract_product_sku(value):
    """Accept None or a string; return the upper-case SKU or 'NaN'.

    A valid SKU is ``SKU-`` followed by one or more ASCII letters or digits,
    bounded so that a malformed extension such as ``SKU-ABC123-extra`` is
    rejected rather than truncated to a valid-looking prefix.
    """
    return _first_match(_PRODUCT_SKU_RE, value)


def extract_promo_code(value):
    """Accept None or a string; return the upper-case code or 'NaN'.

    A valid promotion code is ``B1SAVE-`` .. ``B5SAVE-`` followed by exactly
    two digits, bounded on both sides.  Matching is case-insensitive; the
    returned code is upper-cased.
    """
    return _first_match(_PROMO_CODE_RE, value)


def build_latin_analysis(value):
    """Accept cleaned multilingual text; return Latin analysis or 'NaN'.

    This is a *script filter*, not a transliteration.  Latin-script letters are
    retained exactly as written -- including European diacritics such as
    ``\u00e9``, ``\u00fc``, ``\u00f1``, ``\u00e7`` and ``\u00e5`` -- along with digits, whitespace and
    ordinary punctuation.  Letters belonging to any other script (Cyrillic,
    Arabic, CJK, Devanagari, Kana, ...) are removed, as is script-specific
    punctuation such as ``\u3002``, ``\u3001``, ``\uff0c``, ``\u060c`` and ``\u0964``.

    Returns the literal string ``"NaN"`` when no Latin letter remains.
    """
    text = _to_text(value)
    if text is None or _is_sentinel(text):
        return NAN_SENTINEL

    keep_extras = LATIN_ANALYSIS_KEEP_DIGITS_AND_PUNCTUATION
    kept = []
    for char in text:
        if char.isspace():
            kept.append(" ")
        elif _is_latin_letter(char):
            kept.append(char)
        elif char.isalpha():
            # A letter from another script: drop it.
            continue
        elif not keep_extras:
            # Strict reading: only Latin letters and separating spaces.
            kept.append(" ")
        elif ord(char) < 128:
            # ASCII digits, punctuation and symbols are retained.
            kept.append(char)
        elif char in _LATIN_SAFE_PUNCTUATION:
            kept.append(char)
        else:
            # Non-ASCII digits and script-specific punctuation (\u3002\u3001\uff0c\u060c\u0964) are
            # bound to the removed scripts, so they are dropped as well.
            continue

    analysis = _collapse("".join(kept))
    if not analysis:
        return NAN_SENTINEL
    if not any(_is_latin_letter(char) for char in analysis):
        return NAN_SENTINEL
    return analysis


def contains_non_latin_script(value):
    """Accept cleaned multilingual text; return a Python bool.

    ``True`` when at least one alphabetic character belongs to a script other
    than Latin.  Being non-ASCII is not sufficient: ``caf\u00e9``, ``m\u00fcller`` and
    ``a\u00e7\u00e3o`` are pure Latin script and therefore return ``False``.  Digits,
    punctuation, symbols and whitespace are ignored entirely.
    """
    text = _to_text(value)
    if text is None or _is_sentinel(text):
        return False
    for char in text:
        if char.isalpha() and not _is_latin_letter(char):
            return True
    return False


# ---------------------------------------------------------------------------
# 4.  Self-check against the published public test cases
#
#     Executed only when the module is run directly, so importing the module
#     stays free of side effects.  The cases are inlined deliberately: the
#     functions themselves must never touch the file system.
# ---------------------------------------------------------------------------

_PUBLIC_CASES = [
    ("TXT-01", "clean_narrative_text",
     "[SYSTEM] <p>Leave at reception</p> PROMO: B3SAVE-24 https://orders.example/help",
     "leave at reception"),
    ("TXT-02", "extract_promo_code",
     "[SYSTEM] <p>Leave at reception</p> PROMO: B3SAVE-24",
     "B3SAVE-24"),
    ("TXT-03", "clean_narrative_text",
     "[SOURCE: mobile-app] <p>Caf&eacute; setup was easy \U0001F60A</p> "
     "Reference: HORD123456 | SKU: SKU-ABC123 #verified-buyer",
     "caf\u00e9 setup was easy"),
    ("TXT-04", "extract_order_reference",
     "Reference: HORD123456 | SKU: SKU-ABC123", "HORD123456"),
    ("TXT-05", "extract_product_sku",
     "Reference: HORD123456 | SKU: SKU-ABC123", "SKU-ABC123"),
    ("TXT-06", "extract_order_reference",
     "codes XHORD1234567 and HORD12345 are invalid", "NaN"),
    ("TXT-07", "build_latin_analysis",
     "service \u00e9tait bon \u5305\u88c5\u5f88\u597d", "service \u00e9tait bon"),
    ("TXT-08", "contains_non_latin_script",
     "service \u00e9tait bon \u5305\u88c5\u5f88\u597d", "True"),
    ("TXT-09", "build_latin_analysis", "\u5305\u88c5\u5f88\u597d", "NaN"),
    ("TXT-10", "clean_narrative_text",
     "   [VERIFIED_PURCHASE] <div>Reliable     for daily use</div>   ",
     "reliable for daily use"),
    ("TXT-11", "extract_order_reference", "reference: hord123456", "HORD123456"),
    ("TXT-12", "extract_product_sku", "SKU-ABC123-extra", "NaN"),
    ("TXT-13", "extract_promo_code", "promo: b3save-24", "B3SAVE-24"),
    ("TXT-14", "clean_narrative_text", "", "NaN"),
    ("TXT-15", "clean_narrative_text",
     "[CATALOGUE] <p>Portable desk stand</p>", "portable desk stand"),
    ("TXT-16", "clean_narrative_text",
     "[RATING: 4/5] <p>Useful for travel</p>", "useful for travel"),
    ("TXT-17", "clean_narrative_text",
     "<p>Please contact support</p> @store_support", "please contact support"),
    ("TXT-18", "clean_narrative_text",
     "[NOTE] Keep bracketed customer wording",
     "[note] keep bracketed customer wording"),
]


def _run_public_cases():
    """Run the published public cases and print a pass/fail summary."""
    registry = {
        "clean_narrative_text": clean_narrative_text,
        "extract_order_reference": extract_order_reference,
        "extract_product_sku": extract_product_sku,
        "extract_promo_code": extract_promo_code,
        "build_latin_analysis": build_latin_analysis,
        "contains_non_latin_script": contains_non_latin_script,
    }
    failures = 0
    for case_id, func_name, raw_input, expected in _PUBLIC_CASES:
        produced = registry[func_name](raw_input)
        ok = str(produced) == str(expected)
        failures += 0 if ok else 1
        print(f"{case_id:<7} {func_name:<25} {'PASS' if ok else 'FAIL'}")
        if not ok:
            print(f"        expected: {expected!r}")
            print(f"        produced: {produced!r}")
    print(f"\n{len(_PUBLIC_CASES) - failures}/{len(_PUBLIC_CASES)} public cases passed.")
    return failures


if __name__ == "__main__":
    raise SystemExit(1 if _run_public_cases() else 0)
