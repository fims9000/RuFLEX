"""Integration: real RuFLEX API + an explicitly synthetic HTTP frontend."""
import json, os, shutil, signal, socket, subprocess, sys, tempfile, time
from pathlib import Path
from urllib.request import Request, build_opener, ProxyHandler

source=Path(__file__).resolve().parents[2]
open_url=build_opener(ProxyHandler({})).open

def port():
    with socket.socket() as s:
        s.bind(('127.0.0.1',0)); return s.getsockname()[1]

def request(url, data=None, headers=None):
    req=Request(url,data=None if data is None else json.dumps(data).encode(),headers={'Content-Type':'application/json',**(headers or {})})
    with open_url(req, timeout=10) as r:
        body=r.read(); return r.status,(json.loads(body) if body else None),r.headers

def is_open(p):
    with socket.socket() as s:
        s.settimeout(.2); return s.connect_ex(('127.0.0.1',p))==0

with tempfile.TemporaryDirectory(prefix='ruflex-linux-launch-test-') as temp:
    tmp=Path(temp)
    root=tmp/'RuFLEX Linux тест'
    root.mkdir()
    shutil.copy(source/'START.sh',root/'START.sh')
    shutil.copytree(source/'scripts', root/'scripts')
    (root/'src').symlink_to(source/'src',target_is_directory=True)
    frontend=root/'frontend'; (frontend/'node_modules/vite/bin').mkdir(parents=True)
    (frontend/'node_modules/vite/bin/vite.js').write_text('// TEST DOUBLE ONLY\n')
    (frontend/'scripts').mkdir(); shutil.copy(source/'frontend/scripts/check-node-version.mjs',frontend/'scripts/check-node-version.mjs')
    stubbin=tmp/'test-bin';stubbin.mkdir()
    # This stand-in deliberately does not pretend to execute Vite or compile React.
    node=stubbin/'node'
    node.write_text(f'#!{sys.executable}\n'+'''import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
if sys.argv[1].endswith("check-node-version.mjs"):
    sys.exit(0)
if not sys.argv[1].endswith("vite.js"):
    sys.exit(2)
class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200); self.end_headers(); self.wfile.write(b"<html>TEST DOUBLE</html>")
HTTPServer(("127.0.0.1",int(sys.argv[sys.argv.index("--port")+1])),Handler).serve_forever()
''')
    node.chmod(0o755)
    api,studio=port(),port()
    while api==studio: studio=port()
    env={**os.environ,'RUFLEX_PYTHON':sys.executable,'PATH':str(stubbin)+os.pathsep+os.environ['PATH'],'RUFLEX_API_PORT':str(api),'RUFLEX_STUDIO_PORT':str(studio),'RUFLEX_OPEN_BROWSER':'0','PYTHONPATH':'/nonexistent','OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2'}
    log=tmp/'start.log'; base=f'http://127.0.0.1:{api}'; studio_url=f'http://127.0.0.1:{studio}'
    with log.open('w') as f:
        proc=subprocess.Popen(['bash',str(root/'START.sh')],cwd=tmp,env=env,stdout=f,stderr=subprocess.STDOUT)
        try:
            deadline=time.monotonic()+40
            while time.monotonic()<deadline and 'RuFLEX Studio is ready' not in log.read_text():
                if proc.poll() is not None: raise RuntimeError(log.read_text())
                time.sleep(.2)
            assert 'RuFLEX Studio is ready' in log.read_text(),log.read_text()
            code,health,headers=request(base+'/api/health',headers={'Origin':studio_url})
            assert code==200 and health=={'status':'ok','service':'ruflex-studio'}
            assert headers['Access-Control-Allow-Origin']==studio_url
            print('PASS real API health and custom-port CORS')
            project=tmp/'Проект с пробелами'
            code,body,_=request(base+'/api/projects',{'path':str(project),'name':'Linux smoke'})
            assert code==201
            sid=body['session_id']
            assert request(base+'/api/projects/close',{'session_id':sid})[0]==204
            code,body,_=request(base+'/api/projects/open',{'path':str(project),'read_only':True})
            assert code==200
            assert request(base+'/api/projects/close',{'session_id':body['session_id']})[0]==204
            print('PASS real project create / close / reopen with Unicode and spaces')
            # A second launch must refuse an occupied port without terminating the existing instance.
            conflict=subprocess.run(['bash',str(root/'START.sh')],cwd=tmp,env=env,capture_output=True,text=True,timeout=12)
            assert conflict.returncode!=0 and 'no existing process was changed' in conflict.stdout+conflict.stderr
            assert request(base+'/api/health')[0]==200
            print('PASS second launch refuses occupied ports; first stays live')
            print('PASS launcher readiness with explicit frontend test double (not React)')
        finally:
            if proc.poll() is None: proc.send_signal(signal.SIGINT)
            try: code=proc.wait(timeout=15)
            except subprocess.TimeoutExpired: proc.kill();proc.wait();raise
        assert code==0,log.read_text()
        assert not is_open(api) and not is_open(studio),log.read_text()
        print('PASS Ctrl-C stops launcher-owned API and frontend test double')
        print(log.read_text())
