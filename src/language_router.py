# src/language_router.py
"""Lightweight language detection and per-language model routing.

Generalizes the Dutch-vs-English heuristic from routes/email_pollers.py
into a multi-language detector. Zero external dependencies — uses
stopword scoring for Latin-script languages and Unicode-range detection
for CJK / Cyrillic / Arabic / Greek / Hebrew / Thai.
"""

import re
import logging
from typing import Optional, Tuple, Dict

logger = logging.getLogger(__name__)

_WORD_RE = re.compile(r"[a-zà-ÿ]+", re.IGNORECASE)

_STOPWORDS: Dict[str, frozenset] = {
    "en": frozenset(
        "the and you your for are with this that have has not but from "
        "will would can could should please regards best thanks thank "
        "hello dear our their what where when how about there which been "
        "were them they she email is it we all an or of to in".split()
    ),
    "nl": frozenset(
        "het een en van ik je jij jou jouw niet met voor zijn hebben heeft "
        "deze dit ook maar naar wij worden wordt geen nog omdat terwijl "
        "alvast bedankt beste geachte groet vriendelijke hoor even graag "
        "mvg bijlage mij mijn ons onze uw wat waar wanneer hoe kunnen "
        "zullen moeten willen mogen gaan doen maken staan klaar vandaag "
        "morgen gisteren alstublieft hartelijke die dat als uit ons zij "
        "hem hun nog wel tot dan er mee gaat markt de werd".split()
    ),
    "fr": frozenset(
        "le la les un une des dans pour sur avec par est sont ont nous "
        "vous ils elles ce cette ces son sa ses leurs votre notre nos "
        "vos dont que qui dont où comme mais ou donc car ni parce que "
        "pas plus bien très merci bonjour bonsoir s'il vous plaît "
        "madame monsieur cher chère cordialement reçu réponse envoyé "
        "objet fichier pièce jointe phrase français bonjour bonsoir".split()
    ),
    "de": frozenset(
        "der die das ein eine eines einem einen mit von und zu auf für "
        "sich nicht werden ist sind wird haben hat können müssen wollen "
        "sollen dürfen mögen bitte danke vielen grüße sehr geehrte sehr "
        "geehrter liebe lieber warum wann wie wo wer welcher welche "
        "welches diesem dieser diesen meinem meiner deinem deiner ihrem "
        "ihrer unser unsere euer eure es geht schon noch mal dich mir "
        "hier heute morgen gestern guten tag ihnen grüße".split()
    ),
    "es": frozenset(
        "el la los las un una unos unas en de por para con sin sobre "
        "entre según es son está están hemos han tiene tienen nuestro "
        "nuestra sus tu mi su mis tus sus esto eso aquel esta esa "
        "aquella como qué quién dónde cuándo por qué gracias hola "
        "buenos días buenas tardes señor señora estimado estimada "
        "saludos cordiales archivo adjunto que".split()
    ),
    "it": frozenset(
        "il la lo i gli le un una dei delle degli del della nello "
        "nella nell' sull' sullo sulla sul sui sugli per con su in "
        "da di a o e che chi cui dove quando come perché anche più "
        "meno molto tanto grazie ciao buongiorno buonasera arrivederci "
        "salve cordialmente distinto gentile allegato".split()
    ),
    "pt": frozenset(
        "o a os as um uma uns umas do da dos das no na nos nas pelo "
        "pela pelos pelas para com sem entre sobre após perante em "
        "de por que como onde quando quanto quem qual quais porque "
        "obrigado obrigada olá bom dia boa tarde boa noite senhor "
        "senhora prezado prezada atenciosamente anexo".split()
    ),
    "pl": frozenset(
        "i oraz w z na do po za od przez przed nad pod przy ze "
        "nie jest są mają mogą muszą chcą być mieć móc chcieć "
        "to ten ta ci tej tym temu tego tych która które który "
        "którzy jakie jak gdzie kiedy dlaczego ponieważ bardzo "
        "proszę dziękuję dzień dobry do widzenia szanowny witam "
        "cześć masz się pan pani jeszcze także już naszym waszym "
        "państwa witamy serdecznie biurze wasz nasz".split()
    ),
    "ro": frozenset(
        "și în pe la cu din pentru prin după peste sub până "
        "fără că dar sau ori fiind către decât este sunt au "
        "am ai ați au fost poate trebuie poți multumesc bună "
        "ziua salut stimate domn doamnă atașament".split()
    ),
}

_CJK_RANGES = [
    (0x4E00, 0x9FFF),   # CJK Unified Ideographs
    (0x3040, 0x309F),   # Hiragana
    (0x30A0, 0x30FF),   # Katakana
    (0xAC00, 0xD7AF),   # Hangul
]

_CYRILLIC_RANGE = (0x0400, 0x04FF)

_ARABIC_RANGE = (0x0600, 0x06FF)

_GREEK_RANGE = (0x0370, 0x03FF)

_HEBREW_RANGE = (0x0590, 0x05FF)

_THAI_RANGE = (0x0E00, 0x0E7F)

_LANGUAGE_NAMES: Dict[str, str] = {
    "en": "English", "nl": "Dutch", "fr": "French", "de": "German",
    "es": "Spanish", "it": "Italian", "pt": "Portuguese", "pl": "Polish",
    "ru": "Russian", "ja": "Japanese", "ko": "Korean", "zh": "Chinese",
    "ar": "Arabic", "tr": "Turkish", "sv": "Swedish", "da": "Danish",
    "fi": "Finnish", "no": "Norwegian", "cs": "Czech", "hu": "Hungarian",
    "ro": "Romanian", "el": "Greek", "he": "Hebrew", "th": "Thai",
    "vi": "Vietnamese",
}


def _in_unicode_range(ch: str, r: Tuple[int, int]) -> bool:
    cp = ord(ch)
    return r[0] <= cp <= r[1]


def _detect_script(text: str) -> Optional[str]:
    """Detect language by script (CJK, Cyrillic, Arabic, etc.) when
    stopword-based detection doesn't apply."""
    cjk = cyrillic = arabic = greek = hebrew = thai = 0
    total = 0
    for ch in text:
        if not ch.strip():
            continue
        total += 1
        if any(_in_unicode_range(ch, r) for r in _CJK_RANGES):
            cjk += 1
        elif _in_unicode_range(ch, _CYRILLIC_RANGE):
            cyrillic += 1
        elif _in_unicode_range(ch, _ARABIC_RANGE):
            arabic += 1
        elif _in_unicode_range(ch, _GREEK_RANGE):
            greek += 1
        elif _in_unicode_range(ch, _HEBREW_RANGE):
            hebrew += 1
        elif _in_unicode_range(ch, _THAI_RANGE):
            thai += 1

    if total == 0:
        return None

    def majority(cnt):
        return cnt / total > 0.4

    if majority(cjk):
        has_hira_kata = any(
            _in_unicode_range(ch, (0x3040, 0x309F)) or _in_unicode_range(ch, (0x30A0, 0x30FF))
            for ch in text
        )
        has_hangul = any(_in_unicode_range(ch, (0xAC00, 0xD7AF)) for ch in text)
        if has_hira_kata:
            return "ja"
        if has_hangul:
            return "ko"
        return "zh"
    if majority(cyrillic):
        return "ru"
    if majority(arabic):
        return "ar"
    if majority(greek):
        return "el"
    if majority(hebrew):
        return "he"
    if majority(thai):
        return "th"

    return None


def detect_language(text: str, default: str = "en") -> str:
    """Detect the language of *text* using stopword scoring (Latin scripts)
    or Unicode-range detection (CJK, Cyrillic, Arabic, etc.).

    Returns an ISO 639-1 code (e.g. ``"nl"``, ``"fr"``, ``"en"``).
    Falls back to *default* when detection is inconclusive.
    """
    if not text or not text.strip():
        return default

    script_lang = _detect_script(text)
    if script_lang:
        return script_lang

    words = _WORD_RE.findall(text.lower())
    if not words:
        return default

    scores: Dict[str, int] = {}
    for lang, sw in _STOPWORDS.items():
        score = sum(1 for w in words if w in sw)
        if score > 0:
            scores[lang] = score

    if not scores:
        return default

    # Find the highest score
    max_score = max(scores.values())
    # Anything below threshold is noise
    if max_score < 1:
        return default
    # Collect all languages tied at the top score
    tied = [lang for lang, sc in scores.items() if sc >= max_score]
    if len(tied) == 1:
        return tied[0]
    # Tiebreaker: prefer non-English when English is in the tie
    # (English is the default, so being biased toward other languages
    # is better than mis-routing a foreign message to English)
    non_en = [t for t in tied if t != "en"]
    if non_en:
        return non_en[0]
    return tied[0]


def resolve_for_language(
    text: str,
    slot_prefix: str = "default",
    owner: Optional[str] = None,
) -> Tuple[Optional[str], Optional[str], Optional[Dict]]:
    """Detect the language of *text* and return the configured
    (url, model, headers) for that language.

    Falls back to the slot's default model if no language-specific
    routing matches.  Returns ``(None, None, None)`` when nothing
    can be resolved.
    """
    from src.settings import load_settings
    from src.endpoint_resolver import resolve_endpoint, resolve_endpoint_by_id

    lang = detect_language(text)
    if lang == "en":
        return resolve_endpoint(slot_prefix, owner=owner)

    settings = load_settings()
    lr = settings.get("language_routing") or {}
    if not lr.get("enabled"):
        return resolve_endpoint(slot_prefix, owner=owner)

    routing = lr.get("routing") or []
    match = None
    for entry in routing:
        if entry.get("lang") == lang:
            match = entry
            break

    if not match:
        return resolve_endpoint(slot_prefix, owner=owner)

    ep_id = (match.get("endpoint_id") or "").strip()
    model = (match.get("model") or "").strip()

    if ep_id and model:
        resolved = resolve_endpoint_by_id(ep_id, model)
        if resolved:
            logger.info(
                "[lang routing] %s → %s/%s (via ep %s)",
                lang, resolved[0], resolved[1], ep_id,
            )
            return resolved
    elif ep_id:
        resolved = resolve_endpoint_by_id(ep_id)
        if resolved:
            logger.info(
                "[lang routing] %s → %s/%s (via ep %s)",
                lang, resolved[0], resolved[1], ep_id,
            )
            return resolved
    elif model:
        url, cur_model, headers = resolve_endpoint(slot_prefix, owner=owner)
        if url and model:
            logger.info("[lang routing] %s → %s/%s (model swap)", lang, url, model)
            return url, model, headers

    return resolve_endpoint(slot_prefix, owner=owner)


def inject_language_instruction(system_prompt: str, lang: str) -> str:
    """Append a language instruction to the system prompt so the model
    responds in the detected language."""
    name = _LANGUAGE_NAMES.get(lang, lang)
    return f"{system_prompt}\n\nAlways respond in {name}."
