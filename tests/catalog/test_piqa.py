from tests.utils import UnitxtTestCase
from unitxt import get_from_catalog, load_dataset
from unitxt.loaders import LoadFromDictionary


class TestPiqa(UnitxtTestCase):
    def test_scored_split_uses_labeled_validation_questions(self):
        def row(goal, label):
            return {"goal": goal, "sol1": "first", "sol2": "second", "label": label}

        card = get_from_catalog("cards.piqa")
        card.loader = LoadFromDictionary(
            data={
                "train": [row("training question", 0)],
                "validation": [
                    row("first labeled question", 0),
                    row("second labeled question", 1),
                ],
                "test": [
                    row("hidden question one", -1),
                    row("hidden question two", -1),
                ],
            }
        )
        for template in card.templates.items:
            with self.subTest(template=template.__id__):
                ds = load_dataset(
                    card=card, template=template, split="test", use_cache=False
                )
                self.assertEqual(
                    [target.strip() for target in ds["target"]], ["A", "B"]
                )
                self.assertIn("first labeled question", ds[0]["source"])
                self.assertIn("second labeled question", ds[1]["source"])
