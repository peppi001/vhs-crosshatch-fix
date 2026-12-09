"""Public CLI/GUI entry point for VHS Crosshatch Fix."""
import sys

VERSION = '0.1.0-alpha.2'


def main():
    args = sys.argv[1:]
    if args in (['--version'], ['-V']):
        print(f'VHS Crosshatch Fix {VERSION}')
        return 0
    if not args or args == ['--gui']:
        try:
            from gui import launch
            return launch(VERSION)
        except Exception as exc:
            print(f'Could not start GUI: {exc}\nUse --help for CLI usage.', file=sys.stderr)
            return 1
    from engine import main as run_engine
    return run_engine(args)


if __name__ == '__main__':
    sys.exit(main())
