from importlib.metadata import version

import paygym


def test_version_matches_metadata() -> None:
    assert paygym.__version__ == version("paygym")
