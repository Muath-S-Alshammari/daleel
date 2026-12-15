import daleel


def test_version_is_non_empty_string() -> None:
    assert isinstance(daleel.__version__, str)
    assert daleel.__version__
