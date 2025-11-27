from websocket import create_connection
import base64
import json

# A tiny 1x1 PNG (base64) - valid minimal image
b64 = 'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR4nGNgYAAAAAMAAWgmWQ0AAAAASUVORK5CYII='

ws = create_connection("ws://127.0.0.1:8000/ws/live")
print('Connected to', ws)
ws.send(b64)
resp = ws.recv()
print('Received:', resp)
try:
    print('Parsed JSON:', json.loads(resp))
except Exception as e:
    print('JSON parse error:', e)
ws.close()
print('Closed')
