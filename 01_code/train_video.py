"""Training entrypoint. Each pipeline retains its original arguments and recipe."""
import sys
from _entrypoint import dispatch
from training_profiles import prepare

TARGETS={'det':('train_base.py',True),
         'det-seg':('multitask_exp/train_multitask.py',True),
         'three-task':('multitask_exp/train_tracking_multitask.py',True),
         'det-exact':('multitask_exp/train_multitask.py',True),
         'det-seg-exact':('multitask_exp/train_multitask.py',True)}

if __name__=='__main__':
    if len(sys.argv) == 1 or sys.argv[1] in ("--help", "-h"):
        print("Explicit objective profiles: det-exact / det-seg-exact (lambda 1-64, exact rate).")
        print("Compatibility routes det / det-seg retain historical defaults; three-task uses its native recipe.")
    sys.argv[1:] = prepare(sys.argv[1:])
    dispatch(TARGETS)
