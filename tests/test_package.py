import wrforest


def test_version_is_exposed() -> None:
    assert isinstance(wrforest.__version__, str)
    assert wrforest.__version__ != ""
