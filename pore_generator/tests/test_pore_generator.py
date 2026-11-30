import contextlib
import csv
from dataclasses import replace
import io
import json
import math
from pathlib import Path
import random
import statistics
import tempfile
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

from pore_generator.__main__ import main
from pore_generator.generate_batch import generate_batch, split_label
from pore_generator.generation import Config, circle_rectangle_area, generate, sample_radius_mm


class PoreGeneratorTests(unittest.TestCase):
    def test_reproducibility(self):
        config = Config()
        first = generate(config, 42)
        self.assertEqual(first, generate(config, 42))
        self.assertNotEqual(first["pores"], generate(config, 43)["pores"])

    def test_geometry_and_porosity(self):
        config = Config(clearance_um=1)
        sample = generate(config, 42)
        pores = sample["pores"]
        areas = {"explicit": 0.0, "small": 0.0}
        gap = config.clearance_um * 0.001
        for i, pore in enumerate(pores):
            r, x, y = pore["radius_mm"], pore["x_mm"], pore["y_mm"]
            self.assertGreaterEqual(r, config.min_radius_um * 0.001)
            self.assertGreater(min(x, y, config.size_mm - x, config.size_mm - y), r + gap)
            self.assertEqual(pore["kind"], "explicit" if r >= 0.020 else "small")
            for other in pores[:i]:
                self.assertGreater(math.hypot(x - other["x_mm"], y - other["y_mm"]),
                                   r + other["radius_mm"] + gap)
            areas[pore["kind"]] += math.pi * r ** 2
        total = sum(areas.values()) / config.size_mm ** 2
        self.assertGreaterEqual(total, config.target_porosity)
        self.assertLess(total - math.pi * pores[-1]["radius_mm"] ** 2 / config.size_mm ** 2,
                        config.target_porosity)
        self.assertAlmostEqual(total, sample["statistics"]["achieved_porosity"])
        for kind in areas:
            self.assertGreater(areas[kind], 0)
            self.assertAlmostEqual(areas[kind] / config.size_mm ** 2,
                                   sample["statistics"][kind + "_porosity"])

    def test_truncated_log_radius_distribution_and_units(self):
        # Raise the cutoff to exercise truncation; test draws before placement bias.
        config = Config(min_radius_um=20)
        rng = random.Random(10)
        logs = [math.log(sample_radius_mm(rng, config) * 1000) for _ in range(5000)]
        normal = statistics.NormalDist()
        alpha = (math.log(20) - config.radius_mu) / config.radius_sigma
        expected_mean = config.radius_mu + config.radius_sigma * normal.pdf(alpha) / (1 - normal.cdf(alpha))
        self.assertGreaterEqual(min(logs), math.log(20))
        self.assertAlmostEqual(statistics.mean(logs), expected_mean, delta=0.03)
        self.assertGreater(statistics.stdev(logs), 0.2)

    def test_merge_share_zero_keeps_existing_samples(self):
        # The 500-sample dataset was made before merge_share existed; it must still reproduce.
        pores = generate(Config(), 42)["pores"]
        self.assertEqual(len(pores), 72)
        self.assertEqual(pores[0]["radius_mm"], 0.022498854981866503)
        self.assertEqual(pores[0]["x_mm"], 0.2851524838514889)
        self.assertNotIn("cluster", pores[0])

    def test_merged_pores(self):
        config = Config(size_mm=0.1, radius_mu=0.9, radius_sigma=0.43, max_radius_um=5.5,
                        geometric_radius_um=3, target_porosity=0.22, clearance_um=1,
                        mesh_size_um=1, effective_cell_um=50, merge_share=0.7)
        sample = generate(config, 3)
        pores, stats = sample["pores"], sample["statistics"]
        overlaps = lambda a, b: (math.hypot(a["x_mm"] - b["x_mm"], a["y_mm"] - b["y_mm"])
                                 <= a["radius_mm"] + b["radius_mm"])
        pairs = [(a, b) for i, a in enumerate(pores) for b in pores[:i] if overlaps(a, b)]
        self.assertGreater(len(pairs), 10)
        for a, b in pairs:
            self.assertEqual(a["cluster"], b["cluster"])
        for pore in pores:
            cluster = [p for p in pores if p["cluster"] == pore["cluster"]]
            self.assertEqual({p["kind"] for p in cluster}, {pore["kind"]})
            self.assertGreater(min(pore["x_mm"], pore["y_mm"], 0.1 - pore["x_mm"], 0.1 - pore["y_mm"]),
                               pore["radius_mm"] + 0.001)
        # Porosity is the union of the circles: check it with random points.
        rng = random.Random(0)
        points = [(rng.uniform(0, 0.1), rng.uniform(0, 0.1)) for _ in range(40000)]
        inside = sum(any(math.hypot(x - p["x_mm"], y - p["y_mm"]) <= p["radius_mm"] for p in pores)
                     for x, y in points) / len(points)
        self.assertAlmostEqual(stats["achieved_porosity"], inside, delta=0.01)
        self.assertGreaterEqual(stats["achieved_porosity"], config.target_porosity)
        self.assertAlmostEqual(stats["explicit_porosity"] + stats["small_porosity"], stats["achieved_porosity"])
        cells = [v for row in sample["effective_porosity"]["values"] for v in row]
        self.assertAlmostEqual(sum(cells) / len(cells), stats["small_porosity"])

    def test_maximum_radius_cap(self):
        config = Config(max_radius_um=30)
        rng = random.Random(10)
        radii = [sample_radius_mm(rng, config) * 1000 for _ in range(5000)]
        self.assertLessEqual(max(radii), 30)
        self.assertGreater(max(radii), 29)   # the cap trims the tail, it does not shift it
        self.assertGreaterEqual(min(radii), config.min_radius_um)

    def test_circle_rectangle_area(self):
        r = 0.01
        full = math.pi * r ** 2
        self.assertAlmostEqual(circle_rectangle_area(0.025, 0.025, r, 0, 0.05, 0, 0.05) / full, 1)
        self.assertAlmostEqual(circle_rectangle_area(0.05, 0.025, r, 0, 0.05, 0, 0.05) / full, 1 / 2)
        self.assertAlmostEqual(circle_rectangle_area(0.05, 0.05, r, 0, 0.05, 0, 0.05) / full, 1 / 4)
        # An off-center circle split across four cells keeps its whole area.
        parts = [circle_rectangle_area(0.047, 0.053, r, x0, x0 + 0.05, y0, y0 + 0.05)
                 for x0 in (0, 0.05) for y0 in (0, 0.05)]
        self.assertAlmostEqual(sum(parts) / full, 1)

    def test_effective_porosity_grid(self):
        sample = generate(Config(), 42)
        grid = sample["effective_porosity"]
        values = [value for row in grid["values"] for value in row]
        self.assertAlmostEqual(grid["cell_mm"], 0.05)
        self.assertEqual([len(row) for row in grid["values"]], [20] * 20)
        self.assertTrue(all(0 <= value < 1 for value in values))
        self.assertAlmostEqual(statistics.mean(values), sample["statistics"]["small_porosity"])

    def test_invalid_configuration(self):
        for values in ({"size_mm": 0}, {"radius_mu": math.nan}, {"radius_sigma": -1},
                       {"clearance_um": -1}, {"target_porosity": 1}, {"mesh_size_um": 0},
                       {"min_radius_um": 21}, {"size_mm": 0.001}, {"size_mm": True},
                       {"effective_cell_um": 0}, {"effective_cell_um": 30}, {"max_radius_um": 0.5},
                       {"merge_share": -0.1}, {"merge_share": 1.5}):
            with self.subTest(values=values), self.assertRaises(ValueError):
                Config(**values)

    def test_sampling_and_placement_failures(self):
        with patch("pore_generator.generation.random.Random.lognormvariate", return_value=600):
            with self.assertRaisesRegex(ValueError, "cannot fit"):
                generate(Config(), 42)
        with patch("pore_generator.generation.random.Random.lognormvariate", return_value=20), \
                patch("pore_generator.generation.random.Random.uniform", return_value=0.5):
            with self.assertRaisesRegex(ValueError, "could not place.*10000"):
                generate(Config(), 42)
        with patch("pore_generator.generation.random.Random.lognormvariate", return_value=0.5):
            with self.assertRaisesRegex(ValueError, "between the minimum and maximum after 10000"):
                generate(Config(), 42)
        self.assertEqual(generate(replace(Config(), target_porosity=0), 42)["pores"], [])

    def test_cli_files_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = root / "config.json"
            config.write_text('{"target_porosity": 0, "size_mm": 2}', encoding="utf-8")
            output = root / "sample"
            args = ["generate", "--seed", "42", "--output", str(output), "--config", str(config),
                    "--target-porosity", "0.05"]
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(args), 0)
            sample = json.loads((output / "sample.json").read_text())
            self.assertEqual(sample["config"]["target_porosity"], 0.05)
            self.assertEqual(sample["config"]["size_mm"], 2)
            with (output / "pores.csv").open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), sample["statistics"]["pore_count"])
            self.assertEqual(float(rows[0]["radius_mm"]), sample["pores"][0]["radius_mm"])
            with (output / "effective_porosity.csv").open(newline="") as stream:
                cells = list(csv.DictReader(stream))
            self.assertEqual(len(cells), 40 * 40)
            self.assertEqual((float(cells[0]["x_mm"]), float(cells[0]["y_mm"])), (0.025, 0.025))
            self.assertAlmostEqual(float(cells[0]["effective_porosity"]) + float(cells[0]["modulus_factor"]), 1)
            ET.parse(output / "preview.svg")
            original = (output / "sample.json").read_bytes()
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                main(args)
            self.assertEqual(error.exception.code, 2)
            self.assertEqual(original, (output / "sample.json").read_bytes())

    def test_cli_merged_sample_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = root / "config.json"
            config.write_text(json.dumps({"size_mm": 0.1, "radius_mu": 0.9, "radius_sigma": 0.43,
                                          "max_radius_um": 5.5, "geometric_radius_um": 3, "mesh_size_um": 1,
                                          "target_porosity": 0.22, "merge_share": 0.7}), encoding="utf-8")
            output = root / "sample"
            with contextlib.redirect_stdout(io.StringIO()) as printed:
                self.assertEqual(main(["generate", "--seed", "1", "--output", str(output), "--config", str(config)]), 0)
            sample = json.loads((output / "sample.json").read_text())
            self.assertIn(f"forming {sample['statistics']['merged_pore_count']} merged pores", printed.getvalue())
            with (output / "pores.csv").open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([row["cluster"] for row in rows], [str(p["cluster"]) for p in sample["pores"]])
            self.assertFalse((output / "material_mesh").exists())  # no Gmsh files for overlapping pores
            with contextlib.redirect_stderr(io.StringIO()) as error, self.assertRaises(SystemExit):
                main(["mesh", "--sample", str(output)])
            self.assertIn("does not support merged", error.getvalue())

    def test_batch_split_labels(self):
        config = Config(target_porosity=0.01)
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            labels = {}
            for count in (4, 8):
                output = Path(directory) / f"batch-{count}"
                generate_batch(config, count, 0, output, test_fraction=0.5)
                with (output / "split.csv").open(newline="") as stream:
                    labels[count] = {row["seed"]: row["split"] for row in csv.DictReader(stream)}
                self.assertEqual(len(labels[count]), count)
                self.assertEqual(json.loads((output / "batch.json").read_text())["test_fraction"], 0.5)
            # Growing the batch keeps every existing label, so no test sample becomes training data.
            self.assertEqual({seed: labels[8][seed] for seed in labels[4]}, labels[4])
            self.assertEqual(set(labels[8].values()), {"train", "test"})
        self.assertEqual([split_label(seed, 0) for seed in range(20)], ["train"] * 20)
        self.assertEqual([split_label(seed, 1) for seed in range(20)], ["test"] * 20)
        with self.assertRaises(ValueError):
            generate_batch(config, 1, 0, "unused", test_fraction=1.5)


if __name__ == "__main__":
    unittest.main()
