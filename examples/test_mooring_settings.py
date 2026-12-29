import unittest

from mooring_settings import align_mooring, align_mooring_coefficients


class UnifiedMooringTests(unittest.TestCase):
    def test_exact_settings_preserve_geometry(self):
        design = {
            "mooring": {"line_types": [{"name": "chain"}], "water_depth": 200}
        }
        align_mooring(design)
        self.assertEqual(design["mooring"]["moorMod"], 2)
        self.assertEqual(design["mooring"]["water_density"], 1025.0)
        self.assertEqual(design["mooring"]["water_depth"], 200)
        self.assertEqual(design["mooring"]["line_types"][0], {
            "name": "chain",
            "diameter": 0.185,
            "mass_density": 685.0,
            "stiffness": 3270e6,
            "transverse_added_mass": 1.0,
            "tangential_added_mass": 1.0,
            "transverse_drag": 2.0,
            "tangential_drag": 1.15,
        })

    def test_multiple_line_types_rejected(self):
        with self.assertRaises(ValueError):
            align_mooring({"mooring": {"line_types": [{}, {}]}})

    def test_coefficient_alignment_preserves_structural_geometry(self):
        design = {
            "mooring": {
                "line_types": [{
                    "diameter": 0.333,
                    "mass_density": 685.0,
                    "stiffness": 3270e6,
                    "transverse_added_mass": 1.0,
                    "tangential_added_mass": 0.0,
                    "transverse_drag": 1.6,
                    "tangential_drag": 0.1,
                }]
            }
        }
        align_mooring_coefficients(design)
        line_type = design["mooring"]["line_types"][0]
        self.assertEqual(line_type["diameter"], 0.333)
        self.assertEqual(line_type["mass_density"], 685.0)
        self.assertEqual(line_type["stiffness"], 3270e6)
        self.assertEqual(line_type["transverse_added_mass"], 1.0)
        self.assertEqual(line_type["tangential_added_mass"], 1.0)
        self.assertEqual(line_type["transverse_drag"], 2.0)
        self.assertEqual(line_type["tangential_drag"], 1.15)


if __name__ == "__main__":
    unittest.main()
