"""Dispatch to existing canonical CLIs without copying model or loss code."""
from pathlib import Path
import runpy
import sys

ROOT=Path(__file__).resolve().parents[1]


def dispatch(targets):
    args=sys.argv[1:]
    if not args or args[0] in ('--help','-h'):
        print('Usage: python '+Path(sys.argv[0]).name+' PIPELINE [existing CLI arguments]')
        for name,(relative,cli) in targets.items():print('  '+name+' -> '+relative+('' if cli else ' (no CLI arguments)'))
        return
    name=args.pop(0)
    if name not in targets:raise SystemExit('Unknown pipeline: '+name)
    relative,cli=targets[name];target=ROOT/relative
    assert target.is_file() and target.resolve().is_relative_to(ROOT)
    if not cli and args:
        if args in (['--help'],['-h']):print('Runs existing analysis: '+relative+'. No CLI arguments.');return
        raise SystemExit('This existing analysis accepts no CLI arguments')
    sys.path.insert(0,str(ROOT));sys.argv=[str(target),*args]
    runpy.run_path(str(target),run_name='__main__')
