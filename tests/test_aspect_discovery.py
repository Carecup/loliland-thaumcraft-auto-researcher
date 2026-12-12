import json
import unittest
from pathlib import Path

from src.logic.AspectDiscovery import nextDiscovery


class DiscoveryTests(unittest.TestCase):
    def test_all_versions(self):
        config = Path(__file__).resolve().parents[1] / "configs/aspects_configs/aspectsRecipes.json"
        for version, recipes in json.loads(config.read_text(encoding="utf8")).items():
            with self.subTest(version=version):
                counts = {name: 10000 for name, pair in recipes.items() if not pair}
                self.assertEqual(len(counts), 6)
                while steps := nextDiscovery(recipes, counts):
                    self.assertNotIn(steps[-1], counts)
                    for name in steps:
                        if name != steps[-1]:
                            self.assertIn(name, counts)
                        for part in recipes[name]:
                            self.assertGreater(counts[part], 0)
                            counts[part] -= 1
                        counts[name] = counts.get(name, 0) + 1
                self.assertEqual(counts.keys(), recipes.keys())

    def test_shared_ingredients(self):
        recipes = {"a": [], "b": ["a", "a"], "c": ["b", "b"]}
        counts = {"a": 3, "b": 0}
        self.assertEqual(nextDiscovery(recipes, counts), [])
        counts["a"] = 4
        self.assertEqual(nextDiscovery(recipes, counts), ["b", "b", "c"])
        self.assertEqual(counts, {"a": 4, "b": 0})

    def test_skip_unavailable_and_known(self):
        recipes = {"a": [], "b": [], "c": ["a", "b"], "d": ["a", "a"]}
        self.assertEqual(nextDiscovery(recipes, {"a": 2}), ["d"])
        self.assertEqual(nextDiscovery(recipes, {"a": 2, "d": 0}), [])

    def test_cycle(self):
        recipes = {"a": ["a", "a"], "b": ["a", "a"]}
        self.assertEqual(nextDiscovery(recipes, {"a": 0}), [])
