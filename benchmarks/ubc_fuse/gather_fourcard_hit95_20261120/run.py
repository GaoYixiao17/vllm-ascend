import subprocess,shutil
from pathlib import Path
r=Path(__file__).resolve().parent
info=subprocess.check_output(['npu-smi','info'],text=True);(r/'npu-before.txt').write_text(info)
assert all(f'No running processes found in NPU {i}' in info for i in range(4)), 'NPU0-3 busy'
try:
 subprocess.run(['python3',str(r/'pools.py'),'start'],check=True)
 for host in ['node03','node04','node05','node07']:
  shutil.copyfile(r/host/'endpoint.yaml',r/(host+'.yaml'))
 subprocess.run(['docker','exec','kvio-test','bash','-c','source /usr/local/Ascend/ascend-toolkit/set_env.sh; exec python "$1"','_',str(r/'driver.py')],check=True)
finally:
 subprocess.run(['python3',str(r/'pools.py'),'stop'],check=False)
