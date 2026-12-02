#!/usr/bin/env python3
"""
Step 1: parse question (LLM).

Convert traveler question into structured scenario JSON. 

Output: {"passenger": {...}, "items": [{"id", "types", "bag", "attrs"}]}
"""
import argparse, json
from typing import Literal, Union

from pydantic import BaseModel, Field, ValidationInfo, model_validator

from robo_tsa.utils.config import TSA_ITEMS_FILE, build_chat_model
from robo_tsa.utils.ids import slugify, asp_const
from robo_tsa.utils.units import factor
from robo_tsa.extract_asp.extract_common import SCHEMA, Step

ATTRS = SCHEMA["attributes"]
PASSENGER_ATTRS = {n for n, s in ATTRS.items() if s.get("level") == "passenger"}

# ═══════════════════════════════════════════════════════════════════════
# PROMPTS
# ═══════════════════════════════════════════════════════════════════════
PARSE_SYSTEM = """Convert a traveler's TSA baggage question into a JSON scenario. Extract facts only; never decide whether anything is allowed.

### Rules
- One entry in `items` per physical item or container, id "<item>_<n>".
- `types`: item ids from ALLOWED ITEMS; several if more than one fits.
- `bag`: "carry_on" or "checked". If unstated, emit the item twice, once per bag.
- `attrs`: only attributes from ALLOWED ATTRIBUTES, only facts the question states or clearly implies. Leave unknown facts out; never guess.
- [passenger]-level attributes describe the trip and go in `passenger`, never in an item.
- Numbers: {"value": <number>, "unit": "<unit>"}, using a unit listed for the attribute. Use "count" for counts. Booleans: true/false. Enums: one of the listed values.
- Set `medically_necessary` / `reasonable_quantity` only when the traveler says so.

### Example
Question: "In my carry-on I have a 150 ml shampoo in my quart bag, and a 6 oz toothpaste loose in my checked suitcase. I only have one quart bag."
Output: {"passenger": {"quart_bag_count": {"value": 1, "unit": "count"}}, "items": [
  {"id": "shampoo_1", "types": ["shampoo"], "bag": "carry_on",
   "attrs": {"container_volume": {"value": 150, "unit": "ml"}, "in_quart_bag": true}},
  {"id": "toothpaste_1", "types": ["toothpaste"], "bag": "checked",
   "attrs": {"container_volume": {"value": 6, "unit": "oz"}, "in_quart_bag": false}}]}

### Output
Return ONLY a JSON object: {"passenger": {}, "items": [{"id": "<item>_1", "types": ["<item id>"], "bag": "carry_on", "attrs": {}}]}
""".replace("{", "{{").replace("}", "}}")

PARSE_HUMAN = """## ALLOWED ATTRIBUTES
{attributes}

## ALLOWED ITEMS
{items}

## QUESTION
{question}

Return the JSON object now."""

PARSE_REPAIR = """Common fixes:
- `types` must be item ids from ALLOWED ITEMS.
- `attrs` keys must be attribute names from ALLOWED ATTRIBUTES; [passenger] ones go in `passenger`.
- Numeric values must be {"value": number, "unit": "<unit>"} with a unit listed for the attribute.
- `bag` is carry_on or checked."""


# ═══════════════════════════════════════════════════════════════════════
# SCHEMA
# ═══════════════════════════════════════════════════════════════════════
AttrValue = Union[bool, float, str, dict]


def standardize(name: str, raw) -> AttrValue:
    """Numeric {value, unit} -> {value, unit: canon}. Non-numeric values pass through."""
    spec = ATTRS[name]
    if spec["type"] not in ("number", "integer"):
        return raw
    canon = spec["unit"][0]
    if not isinstance(raw, dict) or "value" not in raw:
        raise ValueError(f"{name}: expected {{'value': ..., 'unit': ...}}, got {raw!r}")
    value, unit = raw["value"], raw.get("unit") or canon
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name}: value must be numeric, got {value!r}")
    conv = 1.0 if unit == canon else factor(unit, canon)
    return {"value": round(value * conv, 6), "unit": canon}


class ScenarioItem(BaseModel):
    id: str
    types: list[str] = Field(min_length=1)
    bag: Literal["carry_on", "checked"]
    attrs: dict[str, AttrValue] = Field(default_factory=dict)


def normalize_item_ids(items: list[ScenarioItem]) -> None:
    """Resolve item ID collisions before ASP conversion."""
    reserved = {asp_const(item.id) for item in items}
    used = set()

    for item in items:
        key = asp_const(item.id)

        if key in used:
            base = key
            suffix = 2
            candidate = f"{base}_{suffix}"

            while candidate in reserved or candidate in used:
                suffix += 1
                candidate = f"{base}_{suffix}"

            item.id = candidate
            key = asp_const(candidate)
            reserved.add(key)

        used.add(key)


# Reviewed singular/plural aliases for TSA item identifiers.
# Only normalize when the target exists in the allowed vocabulary.
ITEM_TYPE_ALIASES = {
    "book": "books",
    "comic_book": "comic_books",
    "flashlight": "flashlights",
    "sandwich": "sandwiches",
    "blenders": "blender",
    "digital_camera": "digital_cameras",
    "phone_charger": "phone_chargers",
    "cell_phone": "cell_phones",
    "laptop": "laptops",
    "desktop_computer": "desktop_computers",
    "tablet": "tablets",
    "headphone": "headphones",
    "speaker": "speakers",
    "power_bank": "power_banks",
    "projector": "projectors",
    "printers": "printer",
    "televisions": "television",
    "football_helmet": "football_helmets",
    "wallet_chain": "wallet_chains",
    "bicycle": "bicycles",
    "bicycle_pump": "bicycle_pumps",
    "golf_ball": "golf_balls",
    "golf_club": "golf_clubs",
    "tennis_racket": "tennis_rackets",
    "pickleball_paddles": "pickleball_paddle",
    "skateboard": "skateboards",
    "snowboard": "snowboards",
    "yoga_mats": "yoga_mat",
    "pillow": "pillows",
    "blanket": "blankets",
    "umbrella": "umbrellas",
    "sleeping_bags": "sleeping_bag",
    "tents": "tent",
    "water_for_baby": "water_for_babies",
    "baby_carriers": "baby_carrier",
    "baby_wipe": "baby_wipes",
    "shampoos": "shampoo",
    "conditioners": "conditioner",
    "toothbrushes": "toothbrush",
    "toothpastes": "toothpaste",
    "lotions": "lotion",
    "perfumes": "perfume",
    "sunscreens": "sunscreen",
    "lipstick": "lipsticks",
    "nail_clipper": "nail_clippers",
    "hair_dryer": "hair_dryers",
    "crutch": "crutches",
    "wheelchair": "wheelchairs",
    "medical_mask": "medical_masks",
    "inhaler": "inhalers",
}


def normalize_item_type(
    name: str,
    valid_items: set[str],
) -> str:
    """Resolve reviewed aliases without guessing unknown item types."""
    if name in valid_items:
        return name

    target = ITEM_TYPE_ALIASES.get(name)

    if target is not None and target in valid_items:
        return target

    return name


class ParsedScenario(BaseModel):
    passenger: dict[str, AttrValue] = Field(default_factory=dict)
    items: list[ScenarioItem]

    @model_validator(mode="after")
    def _check(self, info: ValidationInfo):
        """Reject unknown vocabulary, validate enum/bool types, standardize numeric units."""
        valid_items = set((info.context or {}).get("valid_items") or {})
        errors = []
        for it in self.items:
            it.types = [
                normalize_item_type(t, valid_items)
                for t in it.types
            ]
            errors += [f"{it.id}: unknown item type {t!r}"
                       for t in it.types if valid_items and t not in valid_items]
            errors += [f"{it.id}: unknown attribute {a!r}" for a in it.attrs if a not in ATTRS]
            errors += [f"{it.id}: {a!r} belongs in `passenger`"
                       for a in it.attrs if a in PASSENGER_ATTRS]
        errors += [f"passenger: unknown attribute {a!r}" for a in self.passenger if a not in ATTRS]
        if not errors:
            for owner, attrs in [("passenger", self.passenger)] + [(i.id, i.attrs) for i in self.items]:
                for a, raw in list(attrs.items()):
                    spec = ATTRS[a]
                    try:
                        if spec["type"] == "enum" and raw not in spec["values"]:
                            raise ValueError(f"{a}={raw!r} not in {spec['values']}")
                        if spec["type"] == "boolean" and not isinstance(raw, bool):
                            raise ValueError(f"{a} must be true/false, got {raw!r}")
                        attrs[a] = standardize(a, raw)
                    except (ValueError, KeyError, TypeError) as e:
                        errors.append(f"{owner}: {e}")
        if errors:
            raise ValueError("; ".join(errors[:10]))

        normalize_item_ids(self.items)
        return self


# ═══════════════════════════════════════════════════════════════════════
# STEP INSTANCE
# ═══════════════════════════════════════════════════════════════════════
parse_step = Step(
    "parse_question", PARSE_SYSTEM, PARSE_HUMAN, build_chat_model(), ParsedScenario,
    repair_hint=PARSE_REPAIR,
)


# ═══════════════════════════════════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════════════════════════════════
def load_items(path=TSA_ITEMS_FILE) -> dict[str, str]:
    """item id -> display name, using the same slugs as the rules."""
    return {slugify(e["item"]): e["item"] for e in json.load(open(path, encoding="utf-8"))}


def fmt_items(items: dict[str, str]) -> str:
    return "\n".join(f"- {iid}: {name}" for iid, name in items.items())


def fmt_attributes(attrs: dict) -> str:
    """Attribute name, allowed units / enum values, description (no applies_to)."""
    lines = []
    for name, s in attrs.items():
        extra = []
        if s.get("unit"):
            extra.append("units: " + ", ".join(s["unit"]))
        if s.get("values"):
            extra.append("values: " + ", ".join(s["values"]))
        if s.get("level") == "passenger":
            extra.append("passenger")
        d = s.get("description")
        lines.append(f"- {name}" + (f" [{'; '.join(extra)}]" if extra else "") + (f": {d}" if d else ""))
    return "\n".join(lines)


def parse(question: str, items: dict[str, str] | None = None) -> dict:
    items = items or load_items()
    return parse_step.run(
        inputs=[{"attributes": fmt_attributes(ATTRS), "items": fmt_items(items), "question": question}],
        context=[{"valid_items": list(items)}],
    )[0].model_dump()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    print(json.dumps(parse(ap.parse_args().question), indent=2))