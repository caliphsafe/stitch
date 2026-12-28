from http.server import BaseHTTPRequestHandler
import json, logging
from PIL import UnidentifiedImageError
from engine import digitize, analyze

class handler(BaseHTTPRequestHandler):
    def reply(self,code,data):
        raw=json.dumps(data,separators=(',',':')).encode()
        self.send_response(code)
        self.send_header('Content-Type','application/json')
        self.send_header('Cache-Control','no-store')
        self.send_header('Content-Length',str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)
    def do_GET(self):
        self.reply(200,{'status':'ok','version':'2.0.0-beta'})
    def do_POST(self):
        try:
            size=int(self.headers.get('Content-Length','0'))
            if size<=0 or size>4_000_000:raise ValueError('Image is too large.')
            data=json.loads(self.rfile.read(size))
            if not isinstance(data,dict):raise ValueError('Invalid request.')
            self.reply(200,analyze(data) if data.get('action')=='analyze' else digitize(data))
        except (ValueError,KeyError,TypeError,IndexError,UnidentifiedImageError) as exc:
            self.reply(400,{'error':str(exc)[:250] or 'Invalid artwork or settings.'})
        except Exception:
            logging.exception('Digitizing failed')
            self.reply(500,{'error':'Digitizing failed. Try a smaller design or another file format.'})
