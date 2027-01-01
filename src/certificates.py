"""Certificates for HTTPS downloads. Uses only the standard library and pip."""

import ssl
import urllib.request


def ensure_certificates():
    """
    Let urllib verify HTTPS sites when Python has no certificates of its own.

    Python from python.org on macOS has none until "Install Certificates.command"
    has been run, so every download fails. In that case, use the certificates that
    come with pip. Sites are still verified, and a working setup is left unchanged.
    """
    paths = ssl.get_default_verify_paths()
    context = ssl.create_default_context()
    if paths.cafile or paths.capath or context.get_ca_certs():
        return
    try:
        from pip._vendor import certifi
        context.load_verify_locations(cafile=certifi.where())
    except (ImportError, OSError):
        return  # the download then reports the certificate error itself
    urllib.request.install_opener(
        urllib.request.build_opener(urllib.request.HTTPSHandler(context=context)))
