"""Evaluation entrypoint. Only explicit original CLI arguments start evaluation."""
from _entrypoint import dispatch

TARGETS={'det':('evaluate_vcm.py',True),
         'seg':('multitask_exp/evaluate_mask_proxy.py',True),
         'track':('01_code/tracking_bytetrack/entry.py',True),
         'score-track':('01_code/tracking_bytetrack/score_boxes.py',True),
         'svc':('evaluate_svc_legacy.py',True),
         'traditional':('multitask_exp/evaluate_traditional.py',True)}

if __name__=='__main__':dispatch(TARGETS)
