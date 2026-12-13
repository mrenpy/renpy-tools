import io
import json
import os
import random
import struct
import sys
import tempfile
import unittest
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent.parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import renpy_to_webp as r2w  # noqa: E402

try:
    from PIL import Image
    HAS_PILLOW = True
except ImportError:
    Image = None  # type: ignore[assignment]
    HAS_PILLOW = False


def make_noisy_rgb_image(width: int, height: int, seed: int = 42) -> "Image.Image":
    """Generate a deterministic high-entropy gradient+noise RGB image (compresses well in WebP)."""
    rng = random.Random(seed)
    buf = bytearray(width * height * 3)
    idx = 0
    for y in range(height):
        g_base = (y * 255) // max(1, height - 1)
        for x in range(width):
            r_base = (x * 255) // max(1, width - 1)
            jitter = rng.randint(-12, 12)
            buf[idx] = max(0, min(255, r_base + jitter))
            buf[idx + 1] = max(0, min(255, g_base + jitter))
            buf[idx + 2] = max(0, min(255, ((r_base + g_base) // 2) - jitter))
            idx += 3
    return Image.frombytes("RGB", (width, height), bytes(buf))


def make_rgba_sprite(width: int, height: int, seed: int = 7) -> "Image.Image":
    """Generate a deterministic RGBA sprite with transparent margin and textured center."""
    rng = random.Random(seed)
    buf = bytearray(width * height * 4)
    cx, cy = width // 2, height // 2
    rad2 = (min(width, height) // 3) ** 2
    idx = 0
    for y in range(height):
        dy2 = (y - cy) ** 2
        for x in range(width):
            dx2 = (x - cx) ** 2
            if dx2 + dy2 <= rad2:
                buf[idx] = max(0, min(255, (x * 3) % 255 + rng.randint(-8, 8)))
                buf[idx + 1] = max(0, min(255, (y * 2) % 255 + rng.randint(-8, 8)))
                buf[idx + 2] = 180
                buf[idx + 3] = 255 if (dx2 + dy2) <= rad2 * 0.8 else 160
            else:
                buf[idx] = 0
                buf[idx + 1] = 0
                buf[idx + 2] = 0
                buf[idx + 3] = 0
            idx += 4
    return Image.frombytes("RGBA", (width, height), bytes(buf))


def make_flat_ui_png(width: int, height: int) -> "Image.Image":
    """Generate a flat-color RGBA UI frame (should stay lossless in balanced mode)."""
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    px = img.load()
    for y in range(height):
        for x in range(width):
            if x < 4 or y < 4 or x >= width - 4 or y >= height - 4:
                px[x, y] = (240, 200, 80, 255)
            else:
                px[x, y] = (20, 30, 50, 220)
    return img


class UnitTestsWithoutPillow(unittest.TestCase):
    def test_scan_rpy_strings_ignores_comments_and_handles_escapes(self) -> None:
        src = (
            '# image bg fake = "images/fake.png"\n'
            'image bg room = "images/room #1.png"  # trailing "images/ignored.jpg"\n'
            'define x = r\'gui\\btn_idle.png\'\n'
            'e "Привет, \\"images/quoted.png\\" и {image=gui/coin.png}!"\n'
            'define multi = """\n'
            'images/multiline.png\n'
            '"""\n'
        )
        toks = r2w.scan_rpy_strings(src)
        contents = [t.content for t in toks]
        self.assertIn("images/room #1.png", contents)
        self.assertIn("gui\\btn_idle.png", contents)
        self.assertNotIn("images/fake.png", contents)
        self.assertNotIn("images/ignored.jpg", contents)
        # Verify exact slices match original text
        for t in toks:
            self.assertEqual(src[t.content_start:t.content_end], t.content)

    def test_template_to_regex(self) -> None:
        rx = r2w.template_to_regex("gui/button/choice_[prefix_]background.png")
        self.assertIsNotNone(rx)
        assert rx is not None
        self.assertTrue(rx.match("gui/button/choice_idle_background.png"))
        self.assertTrue(rx.match("gui/button/choice_hover_background.png"))
        self.assertTrue(rx.match("gui/button/choice_background.png"))
        self.assertFalse(rx.match("gui/button/other_idle_background.png"))
        self.assertFalse(rx.match("gui/button/sub/choice_idle_background.png"))

        rx2 = r2w.template_to_regex("gui/btn_%s.png")
        self.assertIsNotNone(rx2)
        assert rx2 is not None
        self.assertTrue(rx2.match("gui/btn_idle.png"))
        self.assertTrue(rx2.match("gui/btn_selected_hover.png"))

        # Overly generic template must be rejected
        self.assertIsNone(r2w.template_to_regex("[name].png"))
        self.assertIsNone(r2w.template_to_regex("%s.jpg"))

    def test_glob_matches_posix(self) -> None:
        self.assertTrue(r2w.glob_matches_posix("gui/special/a/b.png", "gui/special/**"))
        self.assertTrue(r2w.glob_matches_posix("gui/special/b.png", "gui/special/**"))
        self.assertFalse(r2w.glob_matches_posix("images/special/b.png", "gui/special/**"))
        self.assertTrue(r2w.glob_matches_posix("images/BG_01.PNG", "images/bg_*.png"))

    def test_live_progress_tty_and_non_tty_rendering(self) -> None:
        class FakeTTY(io.StringIO):
            encoding = "utf-8"

            def isatty(self) -> bool:
                return True

        # Interactive ANSI 2-line rendering + log above bar
        tty = FakeTTY()
        prog = r2w.LiveProgress(
            "[3/4] Конвертация",
            total_items=2,
            total_bytes=2000,
            enabled=True,
            show_savings=True,
            stream=tty,
            force_ansi=True,
        )
        try:
            prog.start_item("images/bg/very_long_folder_name/background_scene_01.png")
            prog.log("  [1/2] log line")
            prog.advance(
                rel_posix="images/bg/very_long_folder_name/background_scene_01.png",
                orig_bytes=1200,
                webp_bytes=300,
                status="converted",
            )
            prog.start_item("images/bg/scene_02.jpg")
            prog.advance(
                rel_posix="images/bg/scene_02.jpg",
                orig_bytes=800,
                webp_bytes=400,
                status="converted",
            )
        finally:
            prog.close()

        out = tty.getvalue()
        self.assertIn("[3/4] Конвертация", out)
        self.assertIn("100.0%", out)
        self.assertIn("2/2", out)
        self.assertIn("Вес:", out)
        self.assertIn("-65.0%", out)
        self.assertIn("[1/2] log line", out)

        # Non-TTY rendering must contain NO ANSI escape codes
        pipe = io.StringIO()
        prog2 = r2w.LiveProgress(
            "[3/4] Конвертация",
            total_items=2,
            total_bytes=2000,
            enabled=True,
            show_savings=True,
            stream=pipe,
        )
        prog2.advance(rel_posix="a.png", orig_bytes=1000, webp_bytes=250, status="converted")
        prog2.advance(rel_posix="b.png", orig_bytes=1000, webp_bytes=250, status="converted")
        prog2.close()
        out2 = pipe.getvalue()
        self.assertNotIn("\x1b[", out2)
        self.assertIn("[100%] 2/2", out2)
        self.assertIn("-75.0%", out2)

    def test_format_duration_and_truncate_middle(self) -> None:
        self.assertEqual(r2w.format_duration(5), "00:05")
        self.assertEqual(r2w.format_duration(125), "02:05")
        self.assertEqual(r2w.format_duration(3661), "1:01:01")
        short = r2w.truncate_middle("images/very/deep/folder/character_sprite.png", 24)
        self.assertEqual(len(short), 24)
        self.assertIn("...", short)

    def test_fast_dry_run_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            game = root / "game"
            (game / "images").mkdir(parents=True)
            (game / "gui" / "custom").mkdir(parents=True)
            (game / "gui" / "button").mkdir(parents=True)
            (game / "saves").mkdir(parents=True)

            # Dummy files for fast dry run (no Pillow encoding)
            (game / "images" / "bg.jpg").write_bytes(b"x" * 2000)
            (game / "gui" / "window_icon.png").write_bytes(b"x" * 500)
            (game / "gui" / "button" / "navigation_idle_background.png").write_bytes(b"x" * 500)
            (game / "saves" / "auto-1.png").write_bytes(b"x" * 500)
            (game / "gui" / "custom" / "choice_idle_background.png").write_bytes(b"x" * 800)
            (game / "gui" / "custom" / "choice_hover_background.png").write_bytes(b"x" * 800)
            (game / "script.rpy").write_text(
                'image bg room = "images/bg.jpg"\n'
                'define config.window_icon = "gui/window_icon.png"\n'
                'style choice_button:\n'
                '    background Frame("gui/custom/choice_[prefix_]background.png", 4, 4)\n',
                encoding="utf-8",
            )

            cfg = r2w.RunConfig(game_dir=root, dry_run=True, fast_dry_run=True)
            report = r2w.run_optimizer(cfg)

            self.assertEqual(report["converted_count"], 3)  # bg.jpg + 2 custom choice buttons
            self.assertEqual(report["skipped_count"], 2)    # window_icon.png + gui/button/navigation_idle_background.png
            self.assertEqual(report["references_updated"], 2)  # bg.jpg + choice_[prefix_]
            # Ensure nothing changed on disk
            self.assertTrue((game / "images" / "bg.jpg").exists())
            self.assertFalse((game / "images" / "bg.webp").exists())
            self.assertIn("images/bg.jpg", (game / "script.rpy").read_text(encoding="utf-8"))


@unittest.skipUnless(HAS_PILLOW, "Pillow is required for full WebP conversion tests")
class FullIntegrationTests(unittest.TestCase):
    def _create_sample_novel(self, root: Path) -> Path:
        game = root / "game"
        (game / "images" / "bg").mkdir(parents=True)
        (game / "images" / "sprites").mkdir(parents=True)
        (game / "gui" / "custom").mkdir(parents=True)
        (game / "gui" / "button").mkdir(parents=True)
        (game / "tl" / "russian" / "images" / "bg").mkdir(parents=True)
        (game / "saves").mkdir(parents=True)
        (game / "cache").mkdir(parents=True)

        # 1) Large noisy PNG background (should compress dramatically via lossy WebP in balanced mode)
        make_noisy_rgb_image(512, 384, seed=1).save(game / "images" / "bg" / "school day.png", "PNG")
        # 2) Large JPEG background (high quality 98 so WebP q=88 definitely shrinks it)
        make_noisy_rgb_image(512, 384, seed=2).save(game / "images" / "bg" / "night.jpg", "JPEG", quality=98)
        # 3) Large RGBA character sprite (should use lossy RGB + lossless alpha in balanced mode)
        make_rgba_sprite(400, 400, seed=3).save(game / "images" / "sprites" / "eileen_happy.png", "PNG")
        # 4) Opaque RGBA PNG (alpha should be stripped automatically!)
        opaque_rgba = make_noisy_rgb_image(320, 320, seed=4).convert("RGBA")
        opaque_rgba.save(game / "images" / "bg" / "opaque_rgba.png", "PNG")
        # 5) Custom GUI template pair (must use lossless WebP in balanced mode and update template atomically)
        make_flat_ui_png(220, 60).save(game / "gui" / "custom" / "choice_idle_background.png", "PNG", compress_level=1)
        make_flat_ui_png(220, 60).save(game / "gui" / "custom" / "choice_hover_background.png", "PNG", compress_level=1)
        # 5b) Built-in Ren'Py engine GUI buttons (loaded via renpy/common/00gui.rpy -> MUST stay .png!)
        make_flat_ui_png(220, 60).save(game / "gui" / "button" / "navigation_idle_background.png", "PNG", compress_level=1)
        make_flat_ui_png(220, 60).save(game / "gui" / "button" / "slot_idle_background.png", "PNG", compress_level=1)
        # 6) Inline text-tag icon (small UI PNG -> lossless)
        make_flat_ui_png(64, 64).save(game / "gui" / "coin.png", "PNG", compress_level=1)
        # 7) Special Ren'Py files that must be skipped by default
        make_flat_ui_png(64, 64).save(game / "gui" / "window_icon.png", "PNG", compress_level=1)
        make_noisy_rgb_image(300, 200, seed=5).save(game / "presplash.png", "PNG")
        # 8) Translation override linked atomically to base image
        make_noisy_rgb_image(512, 384, seed=6).save(
            game / "tl" / "russian" / "images" / "bg" / "school day.png", "PNG"
        )
        # 9) Collision pair (both foo.png and foo.jpg -> must both be skipped!)
        make_noisy_rgb_image(300, 300, seed=7).save(game / "images" / "bg" / "dup.png", "PNG")
        make_noisy_rgb_image(300, 300, seed=8).save(game / "images" / "bg" / "dup.jpg", "JPEG", quality=95)
        # 10) Already-existing webp collision
        make_noisy_rgb_image(300, 300, seed=9).save(game / "images" / "bg" / "existing.png", "PNG")
        make_noisy_rgb_image(300, 300, seed=9).save(game / "images" / "bg" / "existing.webp", "WEBP", quality=85)
        # 11) Animated PNG (APNG -> must be skipped!)
        f1 = make_flat_ui_png(128, 128)
        f2 = Image.new("RGBA", (128, 128), (100, 20, 20, 255))
        f1.save(game / "images" / "sprites" / "anim.png", "PNG", save_all=True, append_images=[f2], duration=100)
        # 12) Save screenshot inside game/saves/ (must never be touched!)
        make_noisy_rgb_image(200, 150, seed=10).save(game / "saves" / "save-1.png", "PNG")
        # 13) Cache bytecode file
        (game / "cache" / "bytecode-39.rpyb").write_bytes(b"fake-bytecode")
        # 14) Orphan .rpyc and companion .rpyc
        (game / "orphan.rpyc").write_bytes(b"fake-rpyc")
        (game / "script.rpyc").write_bytes(b"fake-rpyc")

        # Write script.rpy with UTF-8 BOM and CRLF line endings!
        script_content = (
            '# Комментарий: "images/bg/school day.png" не должен меняться\r\n'
            'image bg school = "images/bg/school day.png"\r\n'
            'image bg night = "images/bg/night.jpg"\r\n'
            'image eileen happy = "images/sprites/eileen_happy.png"\r\n'
            'image bg opaque = "images/bg/opaque_rgba.png"\r\n'
            'image bg dup_png = "images/bg/dup.png"\r\n'
            'image bg existing = "images/bg/existing.png"\r\n'
            'image anim_test = "images/sprites/anim.png"\r\n'
            'define config.window_icon = "gui/window_icon.png"\r\n'
            'define external_url = "https://example.com/images/bg/night.jpg"\r\n'
            'style choice_button:\r\n'
            '    background Frame("gui/custom/choice_[prefix_]background.png", 4, 4)\r\n'
            'label start:\r\n'
            '    e "Ты получил {image=gui/coin.png} монету! {b}Ура{/b}"\r\n'
            '    return\r\n'
        )
        (game / "script.rpy").write_bytes(b"\xef\xbb\xbf" + script_content.encode("utf-8"))

        # Write options.rpy with build.classify
        (game / "options.rpy").write_text(
            'init python:\n'
            '    build.classify("game/**.png", "archive")\n',
            encoding="utf-8",
        )
        return game

    def test_balanced_conversion_backup_and_rpy_patching(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            game = self._create_sample_novel(root)
            backup_dir = root / "backup"
            report_path = root / "report.json"

            # First run dry-run and confirm zero disk mutations
            dry_cfg = r2w.RunConfig(game_dir=game, mode="balanced", dry_run=True, verbose=True)
            dry_report = r2w.run_optimizer(dry_cfg)
            self.assertGreater(dry_report["converted_count"], 0)
            self.assertGreater(dry_report["saved_bytes"], 0)
            self.assertTrue((game / "images" / "bg" / "school day.png").exists())
            self.assertFalse((game / "images" / "bg" / "school day.webp").exists())

            # Now run real conversion with backup, clean_rpyc, clean_cache, report
            cfg = r2w.RunConfig(
                game_dir=game,
                mode="balanced",
                backup_dir=backup_dir,
                clean_rpyc=True,
                clean_cache=True,
                report_path=report_path,
                verbose=True,
            )
            report = r2w.run_optimizer(cfg)

            # Converted files exist as .webp and originals were deleted
            for rel_webp, rel_orig in [
                ("images/bg/school day.webp", "images/bg/school day.png"),
                ("images/bg/night.webp", "images/bg/night.jpg"),
                ("images/sprites/eileen_happy.webp", "images/sprites/eileen_happy.png"),
                ("images/bg/opaque_rgba.webp", "images/bg/opaque_rgba.png"),
                ("gui/custom/choice_idle_background.webp", "gui/custom/choice_idle_background.png"),
                ("gui/custom/choice_hover_background.webp", "gui/custom/choice_hover_background.png"),
                ("gui/coin.webp", "gui/coin.png"),
                ("tl/russian/images/bg/school day.webp", "tl/russian/images/bg/school day.png"),
            ]:
                self.assertTrue((game / rel_webp).exists(), f"Missing {rel_webp}")
                self.assertFalse((game / rel_orig).exists(), f"Original not removed: {rel_orig}")
                self.assertTrue((backup_dir / rel_orig).exists(), f"Backup missing: {rel_orig}")

            # Verify modes in report: GUI files used lossless, large photos used lossy, opaque RGBA stripped alpha
            conv_map = {item["source"]: item for item in report["converted_files"]}
            self.assertEqual(conv_map["gui/coin.png"]["mode"], "lossless")
            self.assertEqual(conv_map["gui/custom/choice_idle_background.png"]["mode"], "lossless")
            self.assertEqual(conv_map["images/bg/school day.png"]["mode"], "lossy")
            self.assertEqual(conv_map["images/bg/night.jpg"]["mode"], "lossy")
            self.assertTrue(conv_map["images/bg/opaque_rgba.png"]["alpha_stripped"])

            # Verify lossless GUI file is pixel-for-pixel identical to backup original!
            with Image.open(backup_dir / "gui" / "coin.png") as orig_coin, \
                 Image.open(game / "gui" / "coin.webp") as webp_coin:
                self.assertEqual(orig_coin.convert("RGBA").tobytes(), webp_coin.convert("RGBA").tobytes())

            # Verify RGBA sprite preserved alpha channel accurately (alpha_quality=100)
            with Image.open(backup_dir / "images" / "sprites" / "eileen_happy.png") as orig_sp, \
                 Image.open(game / "images" / "sprites" / "eileen_happy.webp") as webp_sp:
                self.assertEqual(webp_sp.mode, "RGBA")
                self.assertEqual(
                    orig_sp.getchannel("A").tobytes(),
                    webp_sp.getchannel("A").tobytes(),
                )

            # Verify skipped files remained untouched!
            for untouched in [
                "gui/window_icon.png",
                "gui/button/navigation_idle_background.png",
                "gui/button/slot_idle_background.png",
                "presplash.png",
                "images/bg/dup.png",
                "images/bg/dup.jpg",
                "images/bg/existing.png",
                "images/bg/existing.webp",
                "images/sprites/anim.png",
                "saves/save-1.png",
            ]:
                self.assertTrue((game / untouched).exists(), f"Should stay untouched: {untouched}")

            # Verify script.rpy edits, BOM preservation, and CRLF preservation!
            raw_script = (game / "script.rpy").read_bytes()
            self.assertTrue(raw_script.startswith(b"\xef\xbb\xbf"), "UTF-8 BOM was lost!")
            self.assertIn(b"\r\n", raw_script, "CRLF line endings were lost!")
            script_text = raw_script.decode("utf-8-sig")

            # Comment untouched
            self.assertIn('# Комментарий: "images/bg/school day.png" не должен меняться', script_text)
            # Converted images updated
            self.assertIn('image bg school = "images/bg/school day.webp"', script_text)
            self.assertIn('image bg night = "images/bg/night.webp"', script_text)
            self.assertIn('image eileen happy = "images/sprites/eileen_happy.webp"', script_text)
            self.assertIn('image bg opaque = "images/bg/opaque_rgba.webp"', script_text)
            self.assertIn('Frame("gui/custom/choice_[prefix_]background.webp", 4, 4)', script_text)
            self.assertIn('{image=gui/coin.webp}', script_text)
            # Unconverted / special / URL references untouched!
            self.assertIn('image bg dup_png = "images/bg/dup.png"', script_text)
            self.assertIn('image bg existing = "images/bg/existing.png"', script_text)
            self.assertIn('image anim_test = "images/sprites/anim.png"', script_text)
            self.assertIn('define config.window_icon = "gui/window_icon.png"', script_text)
            self.assertIn('define external_url = "https://example.com/images/bg/night.jpg"', script_text)

            # options.rpy build.classify glob was NOT corrupted, and warning was emitted
            self.assertIn('build.classify("game/**.png", "archive")', (game / "options.rpy").read_text(encoding="utf-8"))
            warn_cats = {w["category"] for w in report["warnings"]}
            self.assertIn("build_classify", warn_cats)
            self.assertIn("orphan_rpyc", warn_cats)
            self.assertIn("collision", warn_cats)

            # Companion script.rpyc cleaned & backed up; orphan.rpyc untouched; bytecode cache cleaned
            self.assertFalse((game / "script.rpyc").exists())
            self.assertTrue((backup_dir / "script.rpyc").exists())
            self.assertTrue((game / "orphan.rpyc").exists())
            self.assertFalse((game / "cache" / "bytecode-39.rpyb").exists())

            # JSON report is valid
            loaded = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(loaded["converted_count"], 8)

    def test_atomic_template_group_aborts_if_one_member_excluded(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            game = Path(td) / "game"
            (game / "gui").mkdir(parents=True)
            make_flat_ui_png(200, 60).save(game / "gui" / "btn_idle.png", "PNG", compress_level=1)
            make_flat_ui_png(200, 60).save(game / "gui" / "btn_hover.png", "PNG", compress_level=1)
            (game / "screens.rpy").write_text(
                'imagebutton auto "gui/btn_%s.png"\n',
                encoding="utf-8",
            )

            # Exclude ONLY btn_hover.png -> whole template group must abort so btn_%s.png stays valid!
            cfg = r2w.RunConfig(game_dir=game, excludes=["gui/btn_hover.png"])
            report = r2w.run_optimizer(cfg)

            self.assertEqual(report["converted_count"], 0)
            self.assertTrue((game / "gui" / "btn_idle.png").exists())
            self.assertFalse((game / "gui" / "btn_idle.webp").exists())
            self.assertIn('gui/btn_%s.png', (game / "screens.rpy").read_text(encoding="utf-8"))
            self.assertTrue(any(w["category"] == "atomic_group" for w in report["warnings"]))

    def test_lossless_png_mode_and_size_guard(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            game = Path(td) / "game"
            (game / "images").mkdir(parents=True)
            # Noisy PNG encoded losslessly should preserve pixels identically
            make_noisy_rgb_image(128, 128, seed=11).save(game / "images" / "cg.png", "PNG", compress_level=1)
            # Extremely low-quality tiny JPEG where WebP q=95 will be LARGER -> size guard must skip!
            make_noisy_rgb_image(128, 128, seed=12).save(game / "images" / "tiny.jpg", "JPEG", quality=10)
            (game / "script.rpy").write_text(
                'image cg1 = "images/cg.png"\n'
                'image tiny = "images/tiny.jpg"\n',
                encoding="utf-8",
            )

            cfg = r2w.RunConfig(game_dir=game, mode="lossless-png", jpg_quality=95)
            report = r2w.run_optimizer(cfg)

            self.assertTrue((game / "images" / "cg.webp").exists())
            self.assertFalse((game / "images" / "cg.png").exists())
            # tiny.jpg must have been skipped by size guard (webp_not_smaller)
            self.assertTrue((game / "images" / "tiny.jpg").exists())
            self.assertFalse((game / "images" / "tiny.webp").exists())
            skipped = {s["source"]: s["reason"] for s in report["skipped_files"]}
            self.assertEqual(skipped.get("images/tiny.jpg"), "webp_not_smaller")

            txt = (game / "script.rpy").read_text(encoding="utf-8")
            self.assertIn('"images/cg.webp"', txt)
            self.assertIn('"images/tiny.jpg"', txt)

    def test_keep_originals_and_mtime_rpyc_bump(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            game = Path(td) / "game"
            (game / "images").mkdir(parents=True)
            make_noisy_rgb_image(256, 256, seed=21).save(game / "images" / "bg.png", "PNG")
            rpy = game / "script.rpy"
            rpyc = game / "script.rpyc"
            rpy.write_text('image bg = "images/bg.png"\n', encoding="utf-8")
            rpyc.write_bytes(b"compiled")
            # Set rpyc timestamp far in the future to verify mtime bump
            future = rpyc.stat().st_mtime + 3600
            os.utime(rpyc, (future, future))

            cfg = r2w.RunConfig(game_dir=game, keep_originals=True)
            r2w.run_optimizer(cfg)

            self.assertTrue((game / "images" / "bg.png").exists())
            self.assertTrue((game / "images" / "bg.webp").exists())
            self.assertIn('"images/bg.webp"', rpy.read_text(encoding="utf-8"))
            self.assertGreater(rpy.stat().st_mtime, rpyc.stat().st_mtime)

    def test_gui_large_photo_uses_lossy_while_textbox_stays_lossless(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            game = Path(td) / "game"
            (game / "gui").mkdir(parents=True)
            # Full-screen noisy menu background inside gui/ -> should use fast lossy WebP
            make_noisy_rgb_image(800, 600, seed=31).save(game / "gui" / "main_menu.png", "PNG")
            # Wide shallow textbox (640x140, min dim <= 256) inside gui/ -> must stay lossless
            make_noisy_rgb_image(640, 140, seed=32).save(game / "gui" / "textbox.png", "PNG", compress_level=1)
            # Explicitly referenced in gui.rpy / screens.rpy (as in real Ren'Py novels)
            (game / "gui.rpy").write_text(
                'define gui.main_menu_background = "gui/main_menu.png"\n'
                'style window:\n'
                '    background Image("gui/textbox.png")\n',
                encoding="utf-8",
            )

            cfg = r2w.RunConfig(game_dir=game, mode="balanced", method=4)
            report = r2w.run_optimizer(cfg)
            conv_map = {item["source"]: item for item in report["converted_files"]}

            self.assertEqual(conv_map["gui/main_menu.png"]["mode"], "lossy")
            self.assertEqual(conv_map["gui/textbox.png"]["mode"], "lossless")

    def test_engine_gui_and_unreferenced_gui_protected_from_00gui_crash(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            game = Path(td) / "game"
            for sub in ("gui/button", "gui/phone/button", "gui/bar", "gui/scrollbar", "gui/slider", "images"):
                (game / sub).mkdir(parents=True)

            # Standard Ren'Py 00gui.rpy assets (loaded via gui.button_properties without .png in screens.rpy!)
            make_flat_ui_png(200, 50).save(game / "gui" / "button" / "navigation_idle_background.png", "PNG", compress_level=1)
            make_flat_ui_png(200, 50).save(game / "gui" / "button" / "choice_idle_background.png", "PNG", compress_level=1)
            make_flat_ui_png(200, 50).save(game / "gui" / "button" / "slot_idle_background.png", "PNG", compress_level=1)
            make_flat_ui_png(200, 50).save(game / "gui" / "phone" / "button" / "idle_background.png", "PNG", compress_level=1)
            make_flat_ui_png(200, 20).save(game / "gui" / "bar" / "left.png", "PNG", compress_level=1)
            make_flat_ui_png(20, 200).save(game / "gui" / "scrollbar" / "vertical_idle_bar.png", "PNG", compress_level=1)
            make_flat_ui_png(20, 200).save(game / "gui" / "slider" / "vertical_idle_thumb.png", "PNG", compress_level=1)
            # Unreferenced file directly in gui/ (e.g. nvl.png or frame.png not mentioned in game/*.rpy)
            make_flat_ui_png(300, 200).save(game / "gui" / "nvl.png", "PNG", compress_level=1)
            # Explicitly referenced file in gui/ -> SHOULD convert
            make_noisy_rgb_image(512, 384, seed=61).save(game / "gui" / "main_menu.png", "PNG")
            # Auto-loaded image in images/ with 0 .rpy refs -> SHOULD still convert!
            make_noisy_rgb_image(512, 384, seed=62).save(game / "images" / "bg_auto.png", "PNG")

            (game / "screens.rpy").write_text(
                'define gui.main_menu_background = "gui/main_menu.png"\n'
                'style navigation_button:\n'
                '    properties gui.button_properties("navigation_button")\n'
                'style choice_button:\n'
                '    properties gui.button_properties("choice_button")\n',
                encoding="utf-8",
            )

            cfg = r2w.RunConfig(game_dir=game, mode="balanced")
            report = r2w.run_optimizer(cfg)

            converted = {item["source"] for item in report["converted_files"]}
            skipped = {item["source"]: item["reason"] for item in report["skipped_files"]}

            self.assertEqual(converted, {"gui/main_menu.png", "images/bg_auto.png"})
            self.assertEqual(skipped["gui/button/navigation_idle_background.png"], "engine_gui_asset")
            self.assertEqual(skipped["gui/button/choice_idle_background.png"], "engine_gui_asset")
            self.assertEqual(skipped["gui/button/slot_idle_background.png"], "engine_gui_asset")
            self.assertEqual(skipped["gui/phone/button/idle_background.png"], "engine_gui_asset")
            self.assertEqual(skipped["gui/bar/left.png"], "engine_gui_asset")
            self.assertEqual(skipped["gui/scrollbar/vertical_idle_bar.png"], "engine_gui_asset")
            self.assertEqual(skipped["gui/slider/vertical_idle_thumb.png"], "engine_gui_asset")
            self.assertEqual(skipped["gui/nvl.png"], "unreferenced_gui_file")
            # All protected PNGs still exist on disk
            self.assertTrue((game / "gui" / "button" / "navigation_idle_background.png").exists())
            self.assertTrue((game / "gui" / "nvl.png").exists())
            self.assertIn('"gui/main_menu.webp"', (game / "screens.rpy").read_text(encoding="utf-8"))

    def test_implicit_images_dir_resolution_exact_template_and_inline(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            game = Path(td) / "game"
            (game / "images" / "Actions").mkdir(parents=True)
            (game / "images" / "icons").mkdir(parents=True)
            make_noisy_rgb_image(400, 300, seed=41).save(game / "images" / "Actions" / "A1_gather_happy_1.png", "PNG")
            make_noisy_rgb_image(400, 300, seed=42).save(game / "images" / "Actions" / "A1_gather_happy_2.png", "PNG")
            make_flat_ui_png(64, 64).save(game / "images" / "icons" / "star.png", "PNG", compress_level=1)

            (game / "Actions.rpy").write_text(
                'image a1 = "Actions/A1_gather_happy_1.png"\n'
                'image a_tpl = "Actions/A1_gather_happy_%d.png"\n'
                'label start:\n'
                '    e "Бонус {image=icons/star.png}!"\n',
                encoding="utf-8",
            )

            cfg = r2w.RunConfig(game_dir=game, mode="balanced")
            report = r2w.run_optimizer(cfg)

            self.assertEqual(report["converted_count"], 3)
            self.assertEqual(report["references_updated"], 3)
            self.assertFalse(any(w["category"] == "partial_path" for w in report["warnings"]))

            updated = (game / "Actions.rpy").read_text(encoding="utf-8")
            self.assertIn('"Actions/A1_gather_happy_1.webp"', updated)
            self.assertIn('"Actions/A1_gather_happy_%d.webp"', updated)
            self.assertIn('{image=icons/star.webp}', updated)

    def test_large_paletted_png_uses_lossy_and_strips_redundant_srgb_icc(self) -> None:
        from PIL import ImageCms

        with tempfile.TemporaryDirectory() as td:
            game = Path(td) / "game"
            (game / "images" / "Actions").mkdir(parents=True)

            # Large 256-color indexed P-mode PNG (like pngquant output) with embedded sRGB ICC profile
            srgb_bytes = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
            photo = make_noisy_rgb_image(640, 360, seed=51)
            paletted = photo.quantize(colors=256)
            paletted.save(game / "images" / "Actions" / "frame_1.png", "PNG", icc_profile=srgb_bytes)

            # Large ultra-flat 4-color mask -> should still stay lossless
            flat_mask = Image.new("RGB", (640, 360), (0, 0, 0))
            for x in range(100, 300):
                for y in range(100, 200):
                    flat_mask.putpixel((x, y), (255, 255, 255))
            flat_mask.save(game / "images" / "Actions" / "mask.png", "PNG", compress_level=1)

            cfg = r2w.RunConfig(game_dir=game, mode="balanced")
            report = r2w.run_optimizer(cfg)
            conv_map = {item["source"]: item for item in report["converted_files"]}

            # Large 256-color indexed render must go to lossy (high compression), NOT lossless!
            self.assertEqual(conv_map["images/Actions/frame_1.png"]["mode"], "lossy")
            # Flat 2-color mask stays lossless
            self.assertEqual(conv_map["images/Actions/mask.png"]["mode"], "lossless")

            # Verify redundant sRGB ICCP chunk was stripped from output WebP by default
            raw_webp = (game / "images" / "Actions" / "frame_1.webp").read_bytes()
            self.assertNotIn(b"ICCP", raw_webp[:200])
            self.assertNotIn(b"VP8X", raw_webp[:40])


if __name__ == "__main__":
    unittest.main(verbosity=2)
