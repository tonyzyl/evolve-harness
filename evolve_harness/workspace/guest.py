"""Trusted bootstrap: export handles to private tmpfs, then replace this process with isolated Bash."""
import os
from pathlib import Path
import shutil
import socket
import tempfile


def main():
    Path('/scratch/tmp').mkdir()
    shutil.copytree('/seed', '/scratch/work')
    os.chdir('/scratch/work')
    # No writable host output file and no serialized-tree transport ceiling. The controller
    # reads these handles only after the guest PID namespace is gone. Bash never gets this socket.
    root = os.open('/scratch', os.O_RDONLY | os.O_DIRECTORY)
    with tempfile.TemporaryFile(dir='/scratch') as log, socket.socket(fileno=1) as control:
        socket.send_fds(control, [b'W'], [root, log.fileno()])
        os.close(root)
        control.detach()
        os.dup2(log.fileno(), 1)
        os.dup2(log.fileno(), 2)
    os.execv('/bin/bash', ['/bin/bash', '--noprofile', '--norc', '/command'])


if __name__ == '__main__':
    main()
