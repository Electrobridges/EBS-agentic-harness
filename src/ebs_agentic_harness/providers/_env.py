from __future__ import annotations


def load_env_file() -> None:
    """Populate os.environ from a .env file, if python-dotenv is installed.

    No-op when python-dotenv isn't installed -- providers then fall back to
    whatever is already in the OS environment, same as before this existed.
    Never overrides a variable the OS environment already set.
    """
    try:
        from dotenv import find_dotenv, load_dotenv
    except ImportError:
        return
    # usecwd=True: search from the current working directory (e.g. the repo
    # root a script is run from), not from this file's location in site-packages.
    load_dotenv(find_dotenv(usecwd=True))
