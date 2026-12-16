"""Local stateless control loop. Each tab owns its simulation state."""
import sys,json,re,math
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from world import World,ACTIONS

web=Path(__file__).resolve().parent
class Handler(BaseHTTPRequestHandler):
    protocol_version='HTTP/1.1'
    def log_message(self,*args):
        pass
    def reply(self,body,mime='application/json'):
        self.send_response(200)
        self.send_header('Content-Type',mime)
        self.send_header('Content-Length',str(len(body)))
        self.send_header('Cache-Control','no-store' if mime!='image/png' else 'private,max-age=600')
        self.end_headers()
        self.wfile.write(body)
    def do_GET(self):
        path=self.path.split('?')[0]
        if path=='/config':
            self.reply(json.dumps(dict(maps=world.maps,views=world.views,contacts=world.contacts)).encode())
        elif path in ('/','/lab.js','/lab.css'):
            name='lab.html' if path=='/' else path[1:]
            self.reply((web/name).read_bytes(),{'/':'text/html; charset=utf-8','/lab.js':'text/javascript','/lab.css':'text/css'}[path])
        elif re.fullmatch(r'/room[0-3]-[0-2]\.png',path) or path=='/ball.bin':
            self.reply((world.path/path[1:]).read_bytes(),'image/png' if path.endswith('.png') else 'application/octet-stream')
        else:
            self.send_error(404)
    def do_POST(self):
        if self.path!='/step' or self.headers.get_content_type()!='application/json':
            return self.send_error(400)
        try:
            n=int(self.headers.get('Content-Length',0))
            if not 0<n<8192:
                raise ValueError
            msg=json.loads(self.rfile.read(n))
            stage,fit,action,ticks=[msg[k] for k in ('stage','fit','action','ticks')]
            count={'drop':4,'pair':2,**dict.fromkeys(ACTIONS,1)}[action]
            if type(stage)!=int or not 0<=stage<4 or fit not in (0,1) or type(ticks)!=int or not 0<=ticks<=96:
                raise ValueError
            def valid(a,size,limit):
                return len(a)==size and all(type(v) in (float,int) and math.isfinite(v) and abs(v)<=limit for v in a)
            if msg.get('state') is not None:
                for key,d in [('q',7),('v',6),('a',6)]:
                    if not valid(msg['state'][key],count*d,1e6):
                        raise ValueError
            for key,limit in [('impulse',.3),('drag',2)]:
                cmd=msg.get(key)
                if cmd is not None and not (type(cmd[0])==int and 0<=cmd[0]<count and valid(cmd[1:],3,limit)):
                    raise ValueError
            result=world.advance(**msg)
            data=json.dumps(result,allow_nan=False).encode()
        except (ValueError,TypeError,KeyError,IndexError,OverflowError):
            return self.send_error(400)
        self.reply(data)

if __name__=='__main__':
    world=World(Path(sys.argv[1])/'unified')
    http=ThreadingHTTPServer(('127.0.0.1',int(sys.argv[2]) if len(sys.argv)>2 else 8787),Handler)
    print('http://127.0.0.1:'+str(http.server_port),flush=True)
    http.serve_forever()
