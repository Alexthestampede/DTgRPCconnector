#!/usr/bin/env python3
"""Offline regression tests for bundled generation presets."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from drawthings_client import (  # noqa: E402
    ControlNetConfig,
    ImageGenerationConfig,
    LoRAConfig,
)
from presets import (  # noqa: E402
    GenerationPreset,
    PresetNotFoundError,
    get_preset,
    list_presets,
    load_preset,
)


class PresetTests(unittest.TestCase):
    def test_catalog_contains_current_dtline_snapshot(self):
        presets = list_presets()
        self.assertEqual(len(presets), 34)
        self.assertEqual(len({preset.key for preset in presets}), len(presets))

    def test_every_preset_builds_and_serializes_a_config(self):
        for preset in list_presets():
            with self.subTest(preset=preset.key):
                config = preset.to_config(model="test_model.ckpt")
                self.assertIsInstance(config, ImageGenerationConfig)
                self.assertEqual(config.model, "test_model.ckpt")
                self.assertGreater(config.steps, 0)
                self.assertGreater(config.width, 0)
                self.assertGreater(config.height, 0)
                self.assertTrue(config.to_flatbuffer())

    def test_lookup_accepts_stem_and_display_name(self):
        by_stem = get_preset("krea2_turbo")
        self.assertIs(get_preset("KREA2 TURBO"), by_stem)
        self.assertIs(get_preset("krea 2 turbo (official)"), by_stem)
        with self.assertRaises(PresetNotFoundError):
            get_preset("does_not_exist")

    def test_classmethod_applies_overrides(self):
        config = ImageGenerationConfig.from_preset(
            "krea2_turbo", model="krea.ckpt", seed=42, cfg_scale=0.0
        )
        self.assertEqual(config.steps, 8)
        self.assertEqual(config.scheduler, "Euler A Trailing")
        self.assertEqual(config.shift, 3.0)
        self.assertEqual((config.width, config.height), (1024, 1024))
        self.assertEqual(config.seed, 42)
        self.assertEqual(config.cfg_scale, 0.0)

    def test_numeric_sampler_and_clip_skip(self):
        config = get_preset("ponysdxl_official").to_config(model="pony.ckpt")
        self.assertEqual(config.scheduler, "DPM++ 2M AYS")
        self.assertEqual(config.clip_skip, 2)
        self.assertEqual(config.steps, 16)
        self.assertEqual(config.cfg_scale, 5.0)

    def test_hires_fix_units_match_source_format(self):
        # Native Draw Things export: already in 64-pixel scale units.
        exported = get_preset("sd15_official").to_config(model="sd15.ckpt")
        self.assertTrue(exported.hires_fix)
        self.assertEqual(exported.hires_fix_start_width, 8)
        self.assertEqual(exported.hires_fix_start_height, 8)

        # DTLine simplified preset: pixels converted to scale units.
        simplified = get_preset("ltx23_official").to_config(model="ltx.ckpt")
        self.assertEqual(simplified.hires_fix_start_width, 10)
        self.assertEqual(simplified.hires_fix_start_height, 6)
        self.assertEqual(simplified.num_frames, 121)

    def test_tiled_decoding_pixels_are_converted(self):
        config = get_preset("minimax_h3").to_config(model="h3.ckpt")
        self.assertTrue(config.tiled_decoding)
        self.assertEqual(config.decoding_tile_width, 4)
        self.assertEqual(config.decoding_tile_height, 4)
        self.assertEqual(config.decoding_tile_overlap, 1)

    def test_lora_and_control_conversion(self):
        preset = GenerationPreset(
            key="custom",
            name="Custom",
            data={
                "base_resolution": 512,
                "recommended_steps": 4,
                "recommended_cfg": 1.0,
                "sampler": 10,
                "loras": [{"name": "style.ckpt", "weight": 0.75}],
                "controls": [
                    {
                        "file": "canny.ckpt",
                        "inputOverride": 3,
                        "targetBlocks": ["middle"],
                    }
                ],
            },
        )
        config = preset.to_config(model="custom.ckpt")
        self.assertEqual(config.loras, [LoRAConfig("style.ckpt", 0.75)])
        self.assertEqual(len(config.controls), 1)
        self.assertIsInstance(config.controls[0], ControlNetConfig)
        self.assertEqual(config.controls[0].input_override, 3)
        self.assertEqual(config.controls[0].target_blocks, ["middle"])
        self.assertTrue(config.to_flatbuffer())

        bundled_lora = get_preset("anima_turbo").to_config(model="anima.ckpt")
        self.assertEqual(len(bundled_lora.loras), 1)
        self.assertEqual(bundled_lora.loras[0].weight, 1.0)

    def test_prompt_expander_metadata_is_retained(self):
        preset = get_preset("ideogram4_instant")
        self.assertIn("JSON formatter", preset.prompt_expander_system)
        self.assertTrue(preset.to_config(model="ideogram.ckpt").expand_prompt_to_json)

    def test_load_custom_json(self):
        data = {
            "name": "Custom",
            "base_resolution": 512,
            "recommended_steps": 4,
            "recommended_cfg": 1.0,
            "sampler": 10,
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "custom.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            preset = load_preset(path)

        self.assertEqual(preset.key, "custom")
        self.assertEqual(preset.name, "Custom")
        config = preset.to_config(model="custom.ckpt", cfg_scale=0.0)
        self.assertEqual((config.width, config.height), (512, 512))
        self.assertEqual(config.scheduler, "Euler A Trailing")
        self.assertEqual(config.cfg_scale, 0.0)

    def test_invalid_sampler_fails_clearly(self):
        for sampler in (99, "not a sampler"):
            with self.subTest(sampler=sampler):
                preset = GenerationPreset(
                    key="bad",
                    name="Bad",
                    data={"sampler": sampler},
                )
                with self.assertRaises(ValueError):
                    preset.to_config(model="test.ckpt")


if __name__ == "__main__":
    unittest.main(verbosity=2)
