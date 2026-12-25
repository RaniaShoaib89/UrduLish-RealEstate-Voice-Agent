"""
conversation_rules.py

Deterministic rules the agent must not leave to an LLM: Karachi time,
visiting hours, yes/no parsing and FAQ-topic detection. No network, DB or
model access, so everything here can be tested instantly.
"""

import datetime
import re

# Pakistan has no daylight saving, so a fixed offset is exact. Never use
# date.today(): Docker runs in UTC, where "kal" is wrong from 00:00 to 05:00 PKT.
PKT = datetime.timezone(datetime.timedelta(hours=5))

# Matches the published policy (FAQ faq_006 / company brochure).
VISIT_OPEN = datetime.time(10, 0)
VISIT_CLOSE = datetime.time(19, 0)
DEFAULT_VISIT_MINUTES = 60


def now_pkt() -> datetime.datetime:
    return datetime.datetime.now(PKT)


def today_pkt() -> datetime.date:
    return now_pkt().date()


# ---------------------------------------------------------------
# VISIT TIMES
# ---------------------------------------------------------------
def _parse_time(value, latest_pm_hour: int):
    """'3:00' -> 15:00. Visits only run 10:00-19:00, so a small hour is always PM."""
    match = re.fullmatch(r"\s*(\d{1,2}):(\d{2})(?::\d{2})?\s*", str(value or ""))
    if not match:
        return None
    hour, minute = int(match.group(1)), int(match.group(2))
    if 1 <= hour <= latest_pm_hour:
        hour += 12
    try:
        return datetime.time(hour, minute)
    except ValueError:
        return None


def check_visit_slot(date: str, start: str, end: str) -> tuple[dict, str | None]:
    """
    Validates whichever of date/start/end are known so far.

    Returns ({"date", "start", "end"}, problem). Rejected values come back as
    None so the caller is asked again; problem is the spoken reason, or None.
    """
    now = now_pkt()
    result = {"date": None, "start": None, "end": None}
    problem = None

    if date:
        try:
            parsed_date = datetime.date.fromisoformat(date)
        except ValueError:
            parsed_date = None
        if parsed_date and parsed_date < now.date():
            problem = "yeh date guzar chuki hai"
        elif parsed_date:
            result["date"] = parsed_date.isoformat()

    start_time = _parse_time(start, latest_pm_hour=6)
    if start_time is None:
        return result, problem

    base = datetime.datetime.combine(now.date(), start_time)
    close = datetime.datetime.combine(now.date(), VISIT_CLOSE)
    default_end = min(base + datetime.timedelta(minutes=DEFAULT_VISIT_MINUTES), close)

    end_time = _parse_time(end, latest_pm_hour=7)
    end_dt = datetime.datetime.combine(now.date(), end_time) if end_time else default_end
    if end_dt <= base:
        end_dt = default_end
    if end_dt > close and end_dt - base <= datetime.timedelta(minutes=DEFAULT_VISIT_MINUTES):
        end_dt = close

    if start_time < VISIT_OPEN or start_time >= VISIT_CLOSE or end_dt > close:
        return result, problem or "visits subah das baje se shaam saat baje tak hoti hain"
    if result["date"] == now.date().isoformat() and start_time <= now.time():
        return result, problem or "aaj ka yeh waqt guzar chuka hai"

    result["start"] = start_time.strftime("%H:%M")
    result["end"] = end_dt.strftime("%H:%M")
    return result, problem


# ---------------------------------------------------------------
# YES / NO
# ---------------------------------------------------------------
_YES = {
    "haan", "han", "haa", "ha", "haanji", "hanji", "ji", "jee", "yes", "yeah", "yep", "ok", "okay",
    "theek", "thik", "sahi", "bilkul", "zaroor", "zarur", "sure", "confirm", "confirmed",
    "ہاں", "جی", "ٹھیک", "بالکل", "ضرور", "اوکے", "یس",
}
_NO = {
    "nahi", "nahin", "nai", "nhi", "na", "no", "nope", "mat", "rehne", "ruko", "ruk",
    "نہیں", "نہ", "مت", "نو", "رہنے", "رکو",
}
_FILLER = {
    "kar", "karo", "karein", "karen", "karain", "do", "dein", "den", "dain", "dijiye", "hai", "cancel",
    "please", "plz", "yeh", "ye", "isko", "usko", "is", "ko", "abhi", "sir", "it",
    "کر", "کرو", "کریں", "دو", "دیں", "ہے", "کینسل", "پلیز", "یہ", "اس", "کو", "سر",
}


def parse_yes_no(message: str) -> bool | None:
    """
    True/False only when the whole message is a plain yes or no. Anything with
    other content ("ji, ek aur sawal hai", "nahi, Lahore wali") is None, so it
    is never mistaken for consent.
    """
    words = re.findall(r"[^\W\d_]+", (message or "").lower())
    if not words or any(w not in _YES | _NO | _FILLER for w in words):
        return None
    if any(w in _NO for w in words):
        return False
    if any(w in _YES for w in words) or set(words) & {"cancel", "kar", "کینسل", "کر"}:
        return True
    return None


# ---------------------------------------------------------------
# FAQ TOPICS
# ---------------------------------------------------------------
# Embedding similarity cannot make this split: with the project's model,
# "Karachi mein properties dikhayen" scores 0.87 against an FAQ while the real
# FAQ question "ڈاؤن پیمنٹ کتنی ہوتی ہے؟" scores 0.35. Policy vocabulary can.
_FAQ_TOPICS = re.compile(
    r"\b(deposit|down ?payments?|advance|instal?lments?|qist|qisten|qiston|registry|transfer|"
    r"title|papers|kaghaz(?:at)?|documents?|documentation|dispute|loan|mortgage|agreement|"
    r"penalty|jurmana|charges|fees?|guarantee|yield|resale|ntn|noc|booking amount|"
    r"furnished options|best area|pasand na|sirf \w+ mein|"
    r"visits? .*\b(free|family|kis din|kab|timings?|time)|(free|family|timings?) .*\bvisits?)\b"
    r"|ڈپازٹ|ڈیپازٹ|ڈاؤن پیمنٹ|ایڈوانس|قسط|انسٹالمنٹ|رجسٹری|ٹرانسفر|کاغذات|دستاویز|لون|قرض|"
    r"مارگیج|ایگریمنٹ|معاہدہ|جرمانہ|چارجز|فیس|گارنٹی",
    re.IGNORECASE,
)
_CONCRETE_SEARCH = re.compile(
    r"\d\s*[- ]?(bed|bedrooms?|marla|kanal|crore|lakh|lac)\b|\b(ek|do|teen|char|chaar|paanch|panch)\s+"
    r"(bed|bedrooms?|kamr\w*|marla|kanal|crore|lakh)\b|\b(dikha\w*|dekha\w*)\b|کروڑ|لاکھ|دکھا",
    re.IGNORECASE,
)


def is_faq_question(message: str) -> bool:
    """A policy/process question, unless it also carries real search criteria."""
    message = message or ""
    return bool(_FAQ_TOPICS.search(message)) and not (
        _CONCRETE_SEARCH.search(message) and not re.search(r"sirf \w+ mein", message, re.IGNORECASE)
    )
