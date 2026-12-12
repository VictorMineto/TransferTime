from transfertime.archive import restore


def pytest_sessionstart(session):
    restore()
