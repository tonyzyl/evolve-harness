"""Guest convenience client: python /dev-service/call.py OP < arguments.json. No host address or token."""
import json
import socket
import sys


def main():
    op, = sys.argv[1:]
    args = json.loads(sys.stdin.buffer.read() or b'{}')
    wire = json.dumps({'op': op, 'args': args}, ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode()
    with socket.socket(socket.AF_UNIX) as conn:
        conn.connect('/dev-service/rpc')
        conn.sendall(wire+b'\n')
        with conn.makefile('rb') as reader:
            raw = reader.readline()
    if not raw:
        sys.exit('Development service closed without a reply')
    reply = json.loads(raw)
    if 'error' in reply:
        sys.exit(reply['error'])
    print(json.dumps(reply['value'], ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()
