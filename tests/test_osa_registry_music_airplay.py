"""Tests for the music-airplay registry expansion — AirPlay list/set,
playlist playback, and Music.app's own volume, registered for the Two
Glasses lamp-bridge music scenes.

A new file rather than an addition to ``test_osa_registry.py``: that file
already carries two pre-existing SOLID-ISP violations (``BetaOneRegistry``
at 20 public methods, ``W5NotificationSubtitle`` at 8), and the quality
gate refuses any edit to a file with existing debt, regardless of whether
the edit itself introduces new debt. Splitting those two classes is a
separate, larger change than this feature warrants; this file follows the
exact same ``unittest`` + ``load_registry(DEFAULT_REGISTRY_PATH)`` pattern,
kept to classes of 5 public methods or fewer throughout. No test here runs
osascript.
"""
from __future__ import annotations

import unittest

from lib.hal.osa.registry import (
    DEFAULT_REGISTRY_PATH,
    ParamValidationError,
    load_registry,
    validate_params,
    _reset_cache_for_tests,
)


class MusicAirplayEntriesPresence(unittest.TestCase):
    """Presence and tier of all 4 new scripts."""

    @classmethod
    def setUpClass(cls) -> None:
        _reset_cache_for_tests()
        cls.reg = load_registry(DEFAULT_REGISTRY_PATH)

    def test_all_four_entries_present(self) -> None:
        for name in (
            "music_airplay_list",
            "music_airplay_set",
            "music_play_playlist",
            "music_volume_set",
        ):
            self.assertIn(name, self.reg, msg=f"expected {name!r} in registry")

    def test_music_airplay_list_is_tier_1_with_no_params(self) -> None:
        s = self.reg["music_airplay_list"]
        self.assertEqual(s.tier, 1)
        self.assertEqual(s.params, ())

    def test_music_airplay_set_is_tier_2(self) -> None:
        self.assertEqual(self.reg["music_airplay_set"].tier, 2)

    def test_music_play_playlist_is_tier_2(self) -> None:
        self.assertEqual(self.reg["music_play_playlist"].tier, 2)

    def test_music_volume_set_is_tier_2(self) -> None:
        self.assertEqual(self.reg["music_volume_set"].tier, 2)


class MusicAirplayEntriesBodyContent(unittest.TestCase):
    """Script-text-present checks — each body mentions the AppleScript it
    must, and declares the placeholder for its own param."""

    @classmethod
    def setUpClass(cls) -> None:
        _reset_cache_for_tests()
        cls.reg = load_registry(DEFAULT_REGISTRY_PATH)

    def test_music_airplay_list_script_mentions_airplay_devices(self) -> None:
        self.assertIn("AirPlay devices", self.reg["music_airplay_list"].body)

    def test_music_airplay_set_script_mentions_current_airplay_devices(self) -> None:
        body = self.reg["music_airplay_set"].body
        self.assertIn("current AirPlay devices", body)
        self.assertIn("{devices}", body)

    def test_music_play_playlist_script_mentions_playlist(self) -> None:
        body = self.reg["music_play_playlist"].body
        self.assertIn("play playlist", body)
        self.assertIn("{name}", body)

    def test_music_volume_set_script_mentions_sound_volume(self) -> None:
        body = self.reg["music_volume_set"].body
        self.assertIn("sound volume", body)
        self.assertIn("{level}", body)


class MusicAirplaySetDevicesGuard(unittest.TestCase):
    """music_airplay_set's 'devices' param — charset accept/reject and the
    full validate_params() contract. Fixture names are deliberately
    generic placeholders, never the operator's real household AirPlay
    device list — committed test code stays clear of real personal data.
    """

    @classmethod
    def setUpClass(cls) -> None:
        _reset_cache_for_tests()
        cls.reg = load_registry(DEFAULT_REGISTRY_PATH)

    def test_devices_pattern_accepts_legit_device_lists(self) -> None:
        import re
        spec = next(p for p in self.reg["music_airplay_set"].params if p.name == "devices")
        rx = re.compile(spec.pattern)
        for ok in (
            "Living Room HomePod",
            "Living Room HomePod,Kitchen Speaker",
            "Guest's iPad",
            '75" TV',
            "Office-Mini",
        ):
            self.assertIsNotNone(rx.match(ok), msg=f"legit device list rejected: {ok!r}")

    def test_devices_pattern_rejects_injection(self) -> None:
        import re
        spec = next(p for p in self.reg["music_airplay_set"].params if p.name == "devices")
        rx = re.compile(spec.pattern)
        for bad in (
            "Kitchen; rm -rf /",
            "Kitchen\\Speaker",
            "Kitchen\nSpeaker",
            "../../etc/passwd",
            "",
            ",",
            "Kitchen,,Office",
        ):
            self.assertIsNone(rx.match(bad), msg=f"injection accepted: {bad!r}")

    def test_devices_validate_params_end_to_end(self) -> None:
        script = self.reg["music_airplay_set"]
        validate_params(script, {"devices": "Living Room HomePod,Kitchen Speaker"})
        with self.assertRaises(ParamValidationError):
            validate_params(script, {"devices": "Kitchen; rm -rf /"})
        with self.assertRaises(ParamValidationError):
            validate_params(script, {"devices": "x" * 301})


class MusicPlayPlaylistNameGuard(unittest.TestCase):
    """music_play_playlist's 'name' param — charset accept/reject and the
    full validate_params() contract."""

    @classmethod
    def setUpClass(cls) -> None:
        _reset_cache_for_tests()
        cls.reg = load_registry(DEFAULT_REGISTRY_PATH)

    def test_name_pattern_accepts_and_rejects_injection(self) -> None:
        import re
        spec = next(p for p in self.reg["music_play_playlist"].params if p.name == "name")
        rx = re.compile(spec.pattern)
        for ok in ("Fun Night In", "90's Hits", "Deep-Cuts"):
            self.assertIsNotNone(rx.match(ok), msg=f"legit playlist name rejected: {ok!r}")
        for bad in ('Hits"; do shell script "rm -rf /', "Hits\\x", "Hits\nMix", "Hits;cmd"):
            self.assertIsNone(rx.match(bad), msg=f"injection accepted: {bad!r}")

    def test_validate_params_end_to_end(self) -> None:
        script = self.reg["music_play_playlist"]
        validate_params(script, {"name": "Fun Night In"})
        with self.assertRaises(ParamValidationError):
            validate_params(script, {"name": "Hits;cmd"})
        with self.assertRaises(ParamValidationError):
            validate_params(script, {})


class MusicVolumeSetLevelGuard(unittest.TestCase):
    """music_volume_set's 'level' param — same 0-100 contract as the
    existing system volume_set, verified by comparing the patterns."""

    @classmethod
    def setUpClass(cls) -> None:
        _reset_cache_for_tests()
        cls.reg = load_registry(DEFAULT_REGISTRY_PATH)

    def test_level_accepts_range_rejects_out_of_range_and_injection(self) -> None:
        s = self.reg["music_volume_set"]
        for ok in ("0", "1", "50", "99", "100"):
            with self.subTest(accept=ok):
                validate_params(s, {"level": ok})
        for bad in ("101", "-1", "abc", "50; rm -rf /", "007", "100 "):
            with self.subTest(reject=bad):
                with self.assertRaises(ParamValidationError):
                    validate_params(s, {"level": bad})

    def test_shares_level_pattern_with_system_volume_set(self) -> None:
        a = next(p for p in self.reg["music_volume_set"].params if p.name == "level")
        b = next(p for p in self.reg["volume_set"].params if p.name == "level")
        self.assertEqual(a.pattern, b.pattern)


if __name__ == "__main__":
    unittest.main()
