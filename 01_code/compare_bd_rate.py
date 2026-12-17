"""Recompute the Chapter 4 tracking BD-rate tables from the final input CSV."""
from _entrypoint import dispatch

if __name__ == '__main__':
    dispatch({'tracking': ('01_code/tracking_bytetrack/thesis_bd_rate.py', True)})
