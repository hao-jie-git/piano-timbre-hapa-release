"""Safety checks for data split usage."""

from piano_timbre_hapa.safety.split_guard import assert_no_test_in_training

__all__ = ["assert_no_test_in_training"]
