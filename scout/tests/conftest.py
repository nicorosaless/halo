"""Shared test setup: the `timeout` marker is known with or without the pytest-timeout plugin.

Halo runs pytest with --strict-markers and does not install pytest-timeout, so an unregistered
`@pytest.mark.timeout(n)` would stop collection there. With the plugin installed it handles the
marker. Without it, the marker is registered here and does nothing: run the suite under an outer
`timeout`, as the README's test command does.
"""


def pytest_configure(config):
    if not config.pluginmanager.hasplugin("timeout"):
        config.addinivalue_line("markers", "timeout(seconds): limit for the pytest-timeout plugin, if installed")
