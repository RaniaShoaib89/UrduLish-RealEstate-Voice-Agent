"""
recommend.py
Task 4 — Property Recommendation Engine

Scores every available property against the criteria the user actually
gave (budget, city, area, bedrooms, purpose, amenities, investment_goals)
and returns a ranked list with a 0-100 match score plus a per-criterion
breakdown, so the calling LLM can explain *why* each result was picked
rather than just reading off a list.

Structured criteria (budget/city/area/bedrooms/purpose/amenities) are
scored from Postgres. Investment goals are free text, so they're scored
via semantic similarity against the property_description chunks already
sitting in the `realestate_knowledge` Chroma collection (see
ingest_chroma.py) — this reuses Task 3's semantic store rather than
building a second one.
"""
import os
import re
from sqlalchemy import create_engine, text
import chromadb
from chromadb.utils import embedding_functions

DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://rania:mm1234@localhost:5432/realestate_agent")
PERSIST_DIR = "./chroma_store"
CHROMA_COLLECTION = "realestate_knowledge"

engine = create_engine(DATABASE_URL)
_chroma_mode = os.environ.get("CHROMA_MODE", "local").lower()
if _chroma_mode == "http":
    chroma_client = chromadb.HttpClient(
        host=os.environ.get("CHROMA_HOST", "localhost"),
        port=int(os.environ.get("CHROMA_PORT", "8001")),
    )
else:
    chroma_client = chromadb.PersistentClient(path=PERSIST_DIR)

multilingual_ef = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="paraphrase-multilingual-MiniLM-L12-v2"
)

def _normalize_place(value: str) -> str:
    if not value:
        return ""
    value = value.lower().strip()
    value = re.sub(r"[,.]", " ", value)
    value = re.sub(r"\b(city|pakistan|punjab|sindh)\b", " ", value)
    value = re.sub(r"\s+", " ", value).strip()

    _ALIASES = {
        "joher town": "johar town",
        "joher": "johar",
        "juhar town": "johar town",
        "juhar": "johar",
        "bahriya town": "bahria town",
        "bahriya": "bahria",
        "islambad": "islamabad",
        "krachi": "karachi",
        "lahor": "lahore",
        "rawlpindi": "rawalpindi",
        "faisal abad": "faisalabad",
        "gulburg": "gulberg",
        "gulberg iii": "gulberg iii",
        "f 10 markaz": "f-10 markaz",
        "f10 markaz": "f-10 markaz",
        "f 10": "f-10 markaz",
        "f10": "f-10 markaz",
    }
    return _ALIASES.get(value, value)


def _place_matches(requested: str, actual: str) -> bool:
    requested_norm = _normalize_place(requested)
    actual_norm = _normalize_place(actual)
    if not requested_norm or not actual_norm:
        return False
    return requested_norm in actual_norm or actual_norm in requested_norm


WEIGHTS = {
    "budget": 25,
    "city": 15,
    "area": 10,
    "bedrooms": 15,
    "purpose": 10,
    "amenities": 15,
    "investment_goals": 10,
}


# ---------------------------------------------------------------
# 1. CANDIDATE FETCH
# ---------------------------------------------------------------
def fetch_candidates() -> list[dict]:
    query = """
        SELECT p.id, p.title, p.property_type, p.listing_status, p.purpose_tag, p.price,
               p.rent_per_month, p.area_sqft, p.bedrooms,
               l.area_name, l.city, d.name AS developer,
               COALESCE(array_agg(a.name) FILTER (WHERE a.name IS NOT NULL), '{}') AS amenities
        FROM properties p
        JOIN locations l ON p.location_id = l.id
        JOIN developers d ON p.developer_id = d.id
        LEFT JOIN property_amenities pa ON pa.property_id = p.id
        LEFT JOIN amenities a ON a.id = pa.amenity_id
        WHERE p.is_available = TRUE
        GROUP BY p.id, l.area_name, l.city, d.name
    """
    with engine.connect() as conn:
        result = conn.execute(text(query))
        return [dict(row._mapping) for row in result]


# ---------------------------------------------------------------
# 2. SEMANTIC INVESTMENT-GOAL SCORES
# ---------------------------------------------------------------
def investment_goal_scores(investment_goals: str, n_results: int = 20) -> dict[int, float]:
    collection = chroma_client.get_collection(
        CHROMA_COLLECTION, embedding_function=multilingual_ef
    )
    results = collection.query(
        query_texts=[investment_goals],
        n_results=n_results,
        where={"type": "property_description"},
    )

    scores = {}
    for meta, dist in zip(results["metadatas"][0], results["distances"][0]):
        pid = meta.get("property_id")
        if pid is None:
            continue
        similarity = max(0.0, 1 - dist / 2)
        scores[pid] = max(scores.get(pid, 0.0), similarity)
    return scores


# ---------------------------------------------------------------
# 3. SCORING
# ---------------------------------------------------------------
def score_property(prop: dict, criteria: dict, goal_scores: dict[int, float]) -> dict:
    earned = 0.0
    possible = 0.0
    breakdown = {}

    if criteria.get("budget") is not None:
        possible += WEIGHTS["budget"]
        if prop["listing_status"] == "buy":
            price = prop["price"]
        elif prop["listing_status"] == "rent":
            price = prop["rent_per_month"]
        else:
            price = prop["price"] or prop["rent_per_month"]

        type_mismatch = bool(criteria.get("purpose")) and prop["listing_status"] != criteria["purpose"]
        if type_mismatch:
            breakdown["budget"] = 0.0
            breakdown["type_mismatch"] = f"customer wants to {criteria['purpose']}, this listing is for {prop['listing_status']}"
        elif price is not None:
            price = float(price)
            if price <= criteria["budget"]:
                points = WEIGHTS["budget"]
            else:
                over_pct = (price - criteria["budget"]) / criteria["budget"]
                points = max(0.0, WEIGHTS["budget"] * (1 - over_pct / 0.30))
            earned += points
            breakdown["budget"] = round(points, 1)
        else:
            breakdown["budget"] = 0.0

    if criteria.get("city"):
        possible += WEIGHTS["city"]
        points = WEIGHTS["city"] if _place_matches(criteria["city"], prop["city"]) else 0.0
        earned += points
        breakdown["city"] = points

    if criteria.get("area"):
        possible += WEIGHTS["area"]
        points = WEIGHTS["area"] if _place_matches(criteria["area"], prop["area_name"]) else 0.0
        earned += points
        breakdown["area"] = points

    if criteria.get("bedrooms") is not None:
        possible += WEIGHTS["bedrooms"]
        beds = prop["bedrooms"]
        if beds is None:
            points = 0.0
        elif beds == criteria["bedrooms"]:
            points = WEIGHTS["bedrooms"]
        elif beds > criteria["bedrooms"]:
            points = WEIGHTS["bedrooms"] * 0.7
        else:
            points = 0.0
        earned += points
        breakdown["bedrooms"] = round(points, 1)

    if criteria.get("purpose"):
        possible += WEIGHTS["purpose"]
        points = WEIGHTS["purpose"] if prop["listing_status"] == criteria["purpose"] else 0.0
        earned += points
        breakdown["purpose"] = points

    if criteria.get("amenities"):
        possible += WEIGHTS["amenities"]
        wanted = [a.lower() for a in criteria["amenities"]]
        have = [a.lower() for a in prop["amenities"]]
        matched = [w for w in wanted if any(w in h or h in w for h in have)]
        missing = [w for w in wanted if w not in matched]
        points = WEIGHTS["amenities"] * (len(matched) / len(wanted)) if wanted else 0.0
        earned += points
        breakdown["amenities"] = {
            "points": round(points, 1),
            "matched": matched,
            "missing": missing,
        }

    if criteria.get("investment_goals"):
        possible += WEIGHTS["investment_goals"]
        similarity = goal_scores.get(prop["id"], 0.0)
        # Boost properties explicitly tagged as investment in the DB
        tag_bonus = 0.3 if prop.get("purpose_tag") == "investment" else 0.0
        # Extra boost for plots when caller explicitly wants plot/land
        plot_bonus = 0.4 if (criteria.get("_wants_plot") and prop.get("property_type") == "plot") else 0.0
        points = WEIGHTS["investment_goals"] * min(1.0, similarity + tag_bonus + plot_bonus)
        earned += points
        breakdown["investment_goals"] = round(points, 1)

    match_pct = round((earned / possible) * 100, 1) if possible > 0 else 0.0
    return {"score": match_pct, "breakdown": breakdown}


# ---------------------------------------------------------------
# 4. MAIN ENTRY POINT
# ---------------------------------------------------------------
RESIDENTIAL_TYPES = {"house", "apartment", "villa", "bungalow"}
COMMERCIAL_TYPES = {"shop", "office", "commercial", "plaza"}
PLOT_KEYWORDS = ("plot", "land", "zameen", "piece", "marla", "kanal")


def recommend_properties(budget: float = None, city: str = None, area: str = None,
                          bedrooms: int = None, purpose: str = None,
                          amenities: list[str] = None, investment_goals: str = None,
                          property_category: str = None, property_type: str = None,
                          top_n: int = 5) -> list[dict]:
    if property_type in ("plot", "commercial"):
        bedrooms = None  # may linger from an earlier house search

    criteria = {
        "budget": budget, "city": city, "area": area, "bedrooms": bedrooms,
        "purpose": purpose, "amenities": amenities, "investment_goals": investment_goals,
        "property_category": property_category,
    }

    candidates = fetch_candidates()

    if city:
        city_matched = [c for c in candidates if _place_matches(city, c["city"])]
        if not city_matched:
            return [{"no_coverage": True, "requested_city": city}]
        candidates = city_matched

    if area:
        area_matched = [c for c in candidates if _place_matches(area, c["area_name"])]
        if area_matched:
            candidates = area_matched

    if purpose:
        purpose_matched = [c for c in candidates if c["listing_status"] == purpose]
        if purpose_matched:
            candidates = purpose_matched

    if property_type:
        # Falls back to other types when none exist here; the spoken answer
        # then says so (query_agent._type_caveat).
        type_matched = [c for c in candidates if c["property_type"] == property_type]
        if type_matched:
            candidates = type_matched
    elif property_category in ("residential", "commercial"):
        wanted_types = RESIDENTIAL_TYPES if property_category == "residential" else COMMERCIAL_TYPES
        category_matched = [c for c in candidates if c["property_type"] in wanted_types]
        if category_matched:
            candidates = category_matched

    if bedrooms is not None:
        bedroom_capable = [c for c in candidates if c["property_type"] in ("house", "apartment")]
        if bedroom_capable:
            candidates = bedroom_capable

    if not candidates:
        return []

    goal_scores = investment_goal_scores(investment_goals) if investment_goals else {}

    # If investment_goals mentions plot/land/zameen, boost plot-type properties
    investment_wants_plot = investment_goals and any(
        k in investment_goals.lower() for k in PLOT_KEYWORDS
    )
    if investment_wants_plot:
        criteria["_wants_plot"] = True

    scored = []
    for prop in candidates:
        result = score_property(prop, criteria, goal_scores)
        scored.append({**prop, "match_score": result["score"], "match_breakdown": result["breakdown"]})

    scored.sort(key=lambda p: p["match_score"], reverse=True)
    return scored[:top_n]


if __name__ == "__main__":
    results = recommend_properties(
        budget=5000000,
        city="Karachi",
        bedrooms=3,
        amenities=["swimming pool", "security"],
        investment_goals="steady rental income with low maintenance",
        top_n=5,
    )

    print(f"Top {len(results)} recommendations:\n")
    for r in results:
        print(f"{r['match_score']}% match — {r['title']} ({r['city']}, {r['area_name']})")
        print(f"  price={r['price']} | bedrooms={r['bedrooms']} | developer={r['developer']}")
        print(f"  breakdown: {r['match_breakdown']}")
        print()