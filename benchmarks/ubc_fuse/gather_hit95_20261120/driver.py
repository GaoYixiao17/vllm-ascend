import subprocess,os,signal,time,json
from pathlib import Path
r=Path(__file__).resolve().parent
workers=[]
def stop(*args):
 for p,f in workers:
  if p.poll() is None:
   try:os.killpg(p.pid,signal.SIGTERM)
   except ProcessLookupError:pass
 for p,f in workers:
  try:p.wait(timeout=20)
  except subprocess.TimeoutExpired:
   os.killpg(p.pid,signal.SIGKILL);p.wait()
  f.close()
signal.signal(signal.SIGTERM,lambda *_:(stop(),exit(143)))
try:
 for rank in range(8):
  f=(r/f'rank{rank}.log').open('w')
  p=subprocess.Popen(['bash',str(r/'launch.sh'),str(rank)],stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
  workers.append((p,f))
 while any(p.poll() is None for p,f in workers):
  if any(p.poll() not in (None,0) for p,f in workers):raise RuntimeError([(p.pid,p.poll()) for p,f in workers])
  time.sleep(.2)
 assert all(p.returncode==0 for p,f in workers)
finally:stop()
