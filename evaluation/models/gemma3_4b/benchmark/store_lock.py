"""Cross-platform nonblocking file leases for history stores."""
import os

def acquire_lock(path):
    handle=path.open('a+b')
    try:
        if os.name=='nt':
            import msvcrt
            handle.seek(0);msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        return handle
    except BaseException:
        handle.close();raise
