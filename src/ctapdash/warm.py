import argparse
import sys
from pathlib import Path

from ctapdash.io.manifest import analysis_directories
from ctapdash import config
from ctapdash.config import SETTINGS
from ctapdash.io.eeglab import read_eeglab, cached_path


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="ctapdash-warm",
        description="Pre-cache EEGLAB .set metadata for faster loading.",
    )
    parser.add_argument(
        "--config", type=Path, metavar="PATH", help="TOML configuration file"
    )
    parser.add_argument(
        "--clean", action="store_true", help="Discard existing caches first"
    )
    args = parser.parse_args(argv)

    if args.config:
        config.load_from_file(args.config)
    elif not config.load_from_env():
        parser.error(f"no configuration: pass --config or set ${config.ENV_VAR}")

    for source_path in analysis_directories(SETTINGS.sources.values()):
        for subdir in source_path.iterdir():
            if not subdir.name[0].isnumeric():
                continue
            for path in subdir.iterdir():
                if path.suffix != ".set":
                    continue
                if args.clean:
                    cached_path(path).unlink(missing_ok=True)
                if read_eeglab(path, warm=True):
                    print("Caching:", path)
                else:
                    print("Already cached:", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
