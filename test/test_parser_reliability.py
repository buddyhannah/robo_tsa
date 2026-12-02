"""Regression tests for NeSy scenario parser reliability."""

import unittest
from copy import deepcopy

from pydantic import ValidationError

from robo_tsa.answer_questions.step1_parse_question import (
    ITEM_TYPE_ALIASES,
    ParsedScenario,
    ScenarioItem,
    SCHEMA,
    load_items,
    normalize_item_ids,
    normalize_item_type,
)

from robo_tsa.answer_questions.step2_asp_query import (
    scenario_to_lp,
)

from robo_tsa.utils.ids import asp_const


class TestItemIdNormalization(unittest.TestCase):

    def check_ids(self, original_ids, expected_ids):
        items = [
            ScenarioItem(
                id=item_id,
                types=["books"],
                bag="carry_on" if n % 2 == 0 else "checked",
                attrs={},
            )
            for n, item_id in enumerate(original_ids)
        ]

        before = [
            item.model_dump(exclude={"id"})
            for item in items
        ]

        normalize_item_ids(items)

        actual_ids = [item.id for item in items]

        self.assertEqual(actual_ids, expected_ids)
        self.assertEqual(len(items), len(original_ids))

        canonical_ids = [
            asp_const(item.id) for item in items
        ]

        self.assertEqual(
            len(canonical_ids),
            len(set(canonical_ids)),
        )

        after = [
            item.model_dump(exclude={"id"})
            for item in items
        ]

        self.assertEqual(before, after)

        normalize_item_ids(items)

        self.assertEqual(
            [item.id for item in items],
            expected_ids,
        )

    def test_duplicate_ids(self):
        self.check_ids(
            ["battery_1", "battery_1"],
            ["battery_1", "battery_1_2"],
        )

    def test_unique_ids_unchanged(self):
        self.check_ids(
            ["battery_1", "battery_2"],
            ["battery_1", "battery_2"],
        )

    def test_existing_suffix_collision(self):
        self.check_ids(
            ["battery_1", "battery_1", "battery_1_2"],
            ["battery_1", "battery_1_3", "battery_1_2"],
        )

    def test_asp_identifier_collision(self):
        self.check_ids(
            ["Battery-1", "battery_1", "BATTERY_1"],
            ["Battery-1", "battery_1_2", "battery_1_3"],
        )

    def test_multiple_duplicate_ids(self):
        self.check_ids(
            ["rum_1"] * 4,
            ["rum_1", "rum_1_2", "rum_1_3", "rum_1_4"],
        )

    def test_empty_items(self):
        self.check_ids([], [])


class TestVocabularyNormalization(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.valid_items = set(load_items())

    def test_reviewed_aliases(self):
        for alias, target in ITEM_TYPE_ALIASES.items():
            with self.subTest(alias=alias):
                self.assertNotIn(alias, self.valid_items)
                self.assertIn(target, self.valid_items)
                self.assertEqual(
                    normalize_item_type(
                        alias, self.valid_items
                    ),
                    target,
                )

    def test_known_regression_aliases(self):
        expected = {
            "book": "books",
            "flashlight": "flashlights",
            "sandwich": "sandwiches",
            "comic_book": "comic_books",
            "blenders": "blender",
        }

        for alias, target in expected.items():
            with self.subTest(alias=alias):
                self.assertEqual(
                    normalize_item_type(
                        alias, self.valid_items
                    ),
                    target,
                )

    def test_original_vocabulary_preserved(self):
        for name in self.valid_items:
            with self.subTest(name=name):
                self.assertEqual(
                    normalize_item_type(
                        name, self.valid_items
                    ),
                    name,
                )

    def test_unknown_and_unsafe_aliases(self):
        unknown = [
            "fuel_cells",
            "glasses",
            "navigation_gp",
            "tear_ga",
            "bookses",
            "sandwiche",
            "hummu",
            "knive",
            "cheese_creamies",
            "balloons_not_inflateds",
            "pocket_knifes",
            "unknown_xyz",
        ]

        for name in unknown:
            with self.subTest(name=name):
                self.assertEqual(
                    normalize_item_type(
                        name, self.valid_items
                    ),
                    name,
                )

    def test_exact_match_priority(self):
        self.assertEqual(
            normalize_item_type(
                "book", {"book", "books"}
            ),
            "book",
        )

    def test_missing_target(self):
        self.assertEqual(
            normalize_item_type("book", {"blender"}),
            "book",
        )

    def test_empty_vocabulary(self):
        self.assertEqual(
            normalize_item_type("book", set()),
            "book",
        )

    def test_idempotence(self):
        names = (
            set(ITEM_TYPE_ALIASES) | self.valid_items
        )

        for name in names:
            with self.subTest(name=name):
                first = normalize_item_type(
                    name, self.valid_items
                )

                second = normalize_item_type(
                    first, self.valid_items
                )

                self.assertEqual(first, second)


class TestParserIntegration(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.context = {
            "valid_items": list(load_items())
        }

    def validate(self, raw):
        return ParsedScenario.model_validate(
            deepcopy(raw),
            context=self.context,
        ).model_dump()

    def test_combined_normalization_and_asp(self):
        raw = {
            "passenger": {},
            "items": [
                {
                    "id": "book_1",
                    "types": ["book"],
                    "bag": "carry_on",
                    "attrs": {},
                },
                {
                    "id": "book_1",
                    "types": ["book"],
                    "bag": "checked",
                    "attrs": {},
                },
                {
                    "id": "flashlight_1",
                    "types": ["flashlight"],
                    "bag": "carry_on",
                    "attrs": {},
                },
                {
                    "id": "sandwich_1",
                    "types": ["sandwich"],
                    "bag": "carry_on",
                    "attrs": {},
                },
                {
                    "id": "shampoo_1",
                    "types": ["shampoos"],
                    "bag": "carry_on",
                    "attrs": {
                        "container_volume": {
                            "value": 100,
                            "unit": "ml",
                        }
                    },
                },
            ],
        }

        expected_ids = [
            "book_1",
            "book_1_2",
            "flashlight_1",
            "sandwich_1",
            "shampoo_1",
        ]

        expected_types = [
            ["books"],
            ["books"],
            ["flashlights"],
            ["sandwiches"],
            ["shampoo"],
        ]

        result = self.validate(raw)
        items = result["items"]

        self.assertEqual(len(items), 5)

        self.assertEqual(
            [i["id"] for i in items],
            expected_ids,
        )

        self.assertEqual(
            [i["types"] for i in items],
            expected_types,
        )

        self.assertEqual(
            [i["bag"] for i in items],
            [i["bag"] for i in raw["items"]],
        )

        self.assertEqual(
            result["passenger"],
            raw["passenger"],
        )

        for original, validated in zip(
            raw["items"], items
        ):
            self.assertEqual(
                original["attrs"],
                validated["attrs"],
            )

        self.assertEqual(
            items[4]["attrs"]["container_volume"],
            {"value": 100.0, "unit": "ml"},
        )

        lp, warnings = scenario_to_lp(
            result, SCHEMA
        )

        self.assertFalse(warnings)

        expected_facts = [
            "item(book_1).",
            "item(book_1_2).",
            "item_type(book_1,books).",
            "item_type(book_1_2,books).",
            "item_in(book_1,carry_on).",
            "item_in(book_1_2,checked).",
            "item_type(flashlight_1,flashlights).",
            "item_type(sandwich_1,sandwiches).",
            "item_type(shampoo_1,shampoo).",
            "given(shampoo_1,container_volume,100000).",
        ]

        for fact in expected_facts:
            self.assertIn(fact, lp)

        canonical = deepcopy(raw)

        for item, item_id, types in zip(
            canonical["items"],
            expected_ids,
            expected_types,
        ):
            item["id"] = item_id
            item["types"] = types

        canonical_result = self.validate(canonical)

        self.assertEqual(result, canonical_result)

        canonical_lp, canonical_warnings = scenario_to_lp(
            canonical_result, SCHEMA
        )

        self.assertEqual(lp, canonical_lp)
        self.assertEqual(warnings, canonical_warnings)

    def test_unknown_vocabulary_rejected(self):
        for unknown in [
            "fuel_cells",
            "glasses",
            "navigation_gp",
            "unknown_xyz",
        ]:
            with self.subTest(unknown=unknown):
                raw = {
                    "passenger": {},
                    "items": [
                        {
                            "id": "test_1",
                            "types": [unknown],
                            "bag": "carry_on",
                            "attrs": {},
                        }
                    ],
                }

                with self.assertRaisesRegex(
                    ValidationError,
                    "unknown item type",
                ):
                    self.validate(raw)

    def test_multiple_item_types(self):
        raw = {
            "passenger": {},
            "items": [
                {
                    "id": "reading_material_1",
                    "types": ["book", "comic_book"],
                    "bag": "carry_on",
                    "attrs": {},
                }
            ],
        }

        result = self.validate(raw)

        self.assertEqual(
            result["items"][0]["types"],
            ["books", "comic_books"],
        )

    def test_validation_without_vocabulary_context(self):
        raw = {
            "passenger": {},
            "items": [
                {
                    "id": "book_1",
                    "types": ["book"],
                    "bag": "carry_on",
                    "attrs": {},
                }
            ],
        }

        result = ParsedScenario.model_validate(
            raw
        ).model_dump()

        self.assertEqual(
            result["items"][0]["types"],
            ["book"],
        )


if __name__ == "__main__":
    unittest.main()
