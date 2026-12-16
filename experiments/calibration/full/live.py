"""Loopback only. Every returned frame is fully rasterized on CUDA."""
import base64,threading,math
from pipeline import *
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer

web=Path(__file__).parent
scene=Scene(True)
views=[((0.,-2.1,1.58),(0,0,.84),.95),((1.24,-1.85,1.55),(0,0,.84),.95),((0.,-.012,2.52),(0,0,.72),.87)]
size=(800,450)
lock=threading.Lock()

def finite(values,n):
    return len(values)==n and all(type(v) in (float,int) and math.isfinite(v) and abs(v)<=1e5 for v in values)

@torch.no_grad()
def step(m):
    stage,fit,app,action,view,n=[m[k] for k in ('stage','fit','app','action','view','ticks')]
    count={**dict.fromkeys(ACTIONS,1),'drop':4,'pair':2}[action]
    if not all(type(v)==int and 0<=v<limit for v,limit in zip((stage,fit,app,view,n),(4,2,2,3,193))):
        raise ValueError
    s=m.get('state')
    if s is not None and not all(finite(s[k],count*d) for k,d in [('q',7),('v',6),('a',6)]):
        raise ValueError
    cmd=m.get('cmd')
    kwargs={}
    if cmd:
        idx=cmd[1]
        if type(idx)!=int or not 0<=idx<count: raise ValueError
        if cmd[0]=='kick':
            kwargs['impulse']=[idx,.065 if count==1 else .024,0,0]
        elif cmd[0]=='drag' and finite(cmd[2:],3) and max(map(abs,cmd[2:]))<2:
            kwargs['drag']=cmd[1:]
        else: raise ValueError
    with lock:
        state=scene.advance(stage,fit,action,s,n,**kwargs)
        eye,target,focal=views[view]
        pose=gpu(state['q'])
        bg=m.get('background',app)
        if type(bg)!=int or bg not in (0,1):raise ValueError
        rgb=scene.render(pose,scene.appearance(bool(app),bool(bg)),stage,eye,size,target,focal)
        bgr=(rgb.clamp(0,1)*255).round().byte().cpu().numpy()[:,:,::-1]
        ok,data=cv2.imencode('.jpg',bgr,[cv2.IMWRITE_JPEG_QUALITY,87])
        if not ok: raise RuntimeError('encode')
        return dict(state=state,jpg=base64.b64encode(data).decode())

class Handler(BaseHTTPRequestHandler):
    protocol_version='HTTP/1.1'
    def log_message(self,*args):pass
    def reply(self,obj,mime='application/json'):
        buf=obj if isinstance(obj,bytes) else json.dumps(obj,allow_nan=False).encode()
        self.send_response(200)
        self.send_header('Content-Type',mime)
        self.send_header('Cache-Control','no-store')
        self.send_header('Content-Length',str(len(buf)))
        self.end_headers()
        self.wfile.write(buf)
    def do_GET(self):
        if self.path=='/config':
            matrices=[]
            for e,t,f in views:
                V,K=camera(e,t,*size,f)
                matrices.append(dict(eye=e,V=V.tolist(),K=K.tolist()))
            self.reply(dict(maps=scene.maps,views=matrices,contacts=scene.contacts,gpu=torch.cuda.get_device_name(),counts=scene.counts))
        elif self.path=='/lab.css':
            self.reply((CAL/'unified/lab.css').read_bytes(),'text/css')
        elif self.path=='/lab.js':
            self.reply((web/'client.js').read_bytes(),'text/javascript')
        elif self.path=='/':
            html=(CAL/'unified/lab.html').read_text().replace('05E　 /　客厅实验','05G　 /　CUDA GSPLAT').replace('同一张桌子，四次观测','高斯世界 · 实时交互').replace('静态机位 + 动态高斯','全场景 CUDA 高斯渲染').replace('960" height="564','800" height="450')
            html=html.replace('球体校准','世界校准').replace('外观 <input','全场高斯 <input').replace('物性 <input','世界、球与接触 <input')
            html=html.replace('全场高斯 <input','球体高斯 <input').replace('<p class="hint" id="note">','<label>背景与桌面高斯 <input id="background" type="checkbox" checked></label><p class="hint" id="note">')
            self.reply(html.encode(),'text/html; charset=utf-8')
        else:self.send_error(404)
    def do_POST(self):
        if self.path!='/step' or self.headers.get_content_type()!='application/json':
            return self.send_error(400)
        try:
            n=int(self.headers.get('Content-Length',0))
            if not 0<n<8192:raise ValueError
            self.reply(step(json.loads(self.rfile.read(n))))
        except (ValueError,TypeError,KeyError,IndexError,OverflowError):
            self.send_error(400)

if __name__=='__main__':
    step(dict(stage=3,fit=1,app=1,view=0,ticks=0,action='slow'))
    http=ThreadingHTTPServer(('127.0.0.1',int(sys.argv[1])),Handler)
    print('ready',scene.counts,flush=True)
    http.serve_forever()
