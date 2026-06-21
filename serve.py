"""Streamlit entrypoint with SEO routes (/robots.txt, /sitemap.xml)."""
import sys


def main():
    from streamlit.web import cli as stcli
    sys.argv = [
        "streamlit", "run", "app.py",
        "--server.port", "5000",
        "--server.address", "0.0.0.0",
        "--server.headless", "true",
        "--server.enableCORS", "false",
        "--server.enableXsrfProtection", "false",
    ]
    sys.exit(stcli.main())


if __name__ == "__main__":
    main()
