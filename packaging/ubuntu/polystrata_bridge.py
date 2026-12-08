"""Isolated JSON-lines bridge to PolyStrata's own installer and catalog."""
import contextlib
import io
import json
import os
from pathlib import Path
import sys

root, install = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(root))
os.environ['STRATA_CONTROL_INSTALL'] = '1'
os.environ['STRATA_INSTALL_DIR'] = str(install)
os.environ['STRATA_NO_HANDOVER'] = '1'
from tools.strata_mcp import Strata, Tools

s = Strata(root=install, src=root)
tools = Tools(s)
try:
    for line in sys.stdin:
        try:
            request = json.loads(line)
            with contextlib.redirect_stdout(io.StringIO()):
                allowed = next(d for d in tools.defs() if d['name'] == request['name'])['inputSchema']['properties']
                args = {key: value for key, value in (request.get('args') or {}).items() if key in allowed}
                result = tools.call(request['name'], args)
            answer = {'id': request['id'], 'result': result}
        except Exception as error:
            answer = {'id': request.get('id'), 'error': str(error)}
        print(json.dumps(answer), flush=True)
finally:
    for child in s.children:
        if child.poll() is None:
            child.terminate()
