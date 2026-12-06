"""Loopback-only browser QA of an owner-private Site using service access.

No token is put in a URL, file or browser bundle. Stop this gateway after QA.
"""
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import argparse,json,sys
import httpx

parser=argparse.ArgumentParser()
parser.add_argument('--url',required=True)
args=parser.parse_args()
if sys.platform=='win32' and sys.stdin.isatty():
    import ctypes,msvcrt
    h=msvcrt.get_osfhandle(sys.stdin.fileno());mode=ctypes.c_ulong()
    ctypes.windll.kernel32.GetConsoleMode(h,ctypes.byref(mode))
    ctypes.windll.kernel32.SetConsoleMode(h,mode.value & ~4)
print('Ready for browser QA JSON on stdin (input is hidden).',flush=True)
token=json.loads(sys.stdin.readline())['bypass_token']
origin=args.url.rstrip('/')


class Gateway(BaseHTTPRequestHandler):
    def forward(self):
        try:
            length=int(self.headers.get('content-length','0'))
            if length>64*1024*1024:
                self.send_error(413);return
            data=self.rfile.read(length) if length else None
            headers={'OAI-Sites-Authorization':'Bearer '+token}
            for name in ('content-type','accept'):
                if name in self.headers:headers[name]=self.headers[name]
            if self.command=='POST':headers['origin']=origin
            with httpx.Client(timeout=90,follow_redirects=False) as client:
                r=client.request(self.command,origin+self.path,headers=headers,content=data)
            self.send_response(r.status_code)
            for name in ('content-type','content-disposition','cache-control'):
                if name in r.headers:self.send_header(name,r.headers[name])
            self.send_header('Content-Length',str(len(r.content)))
            self.end_headers()
            if self.command!='HEAD':self.wfile.write(r.content)
        except (BrokenPipeError,ConnectionResetError):pass
        except Exception:
            self.send_error(502,'Private Site preview upstream unavailable')
    do_GET=forward
    do_POST=forward
    do_HEAD=forward
    def log_message(self,*args):pass


print('Browser QA: http://127.0.0.1:5174',flush=True)
ThreadingHTTPServer(('127.0.0.1',5174),Gateway).serve_forever()
