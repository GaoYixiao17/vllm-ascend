from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess,sys,time
w=Path(__file__).resolve().parent
bin='/mnt/sfs_turbo/kvio/experiments/ubc-fuse-integrated-20261118/tools/host_server'
def pool(item):
    name,ip=item
    d=w/name
    d.mkdir(exist_ok=True)
    remote='/tmp/'+w.parent.name+'-'+w.name+'-'+name
    prefix=['sudo','-n','bash','-s'] if name=='node05' else ['ssh','-F','/dev/null','-i','/home/bob/.ssh/id_ed25519_kvio_jump','-o','IdentitiesOnly=yes','-o','BatchMode=yes','-o','ConnectTimeout=8','root@'+ip,'bash','-s']
    args=prefix+['--',remote,bin,ip]
    if sys.argv[1]=='start':
        script='''set -eu
umask 077
mkdir "$1"
nohup numactl --cpunodebind=1 --membind=1 "$2" udmac0d1e2 "$3" 33060 "$1/endpoint.yaml" 536870912 </dev/null >"$1/exporter.log" 2>&1 &
p=$!
echo "$p" > "$1/pid"
for n in {1..300}; do
 if grep -q READY "$1/exporter.log"; then cat "$1/endpoint.yaml"; exit 0; fi
 kill -0 "$p" || { cat "$1/exporter.log" >&2; exit 1; }
 sleep 2
done
exit 1
'''
        data=subprocess.check_output(args,input=script,text=True)
        assert 'remote_size: 536870912' in data
        (d/'endpoint.yaml').write_text(data)
    else:
        script='''set -eu
p=$(cat "$1/pid")
if test -r /proc/$p/cmdline && tr '\\0' '\\n' < /proc/$p/cmdline | grep -Fxq "$1/endpoint.yaml"; then kill -TERM "$p"; fi
for n in {1..120}; do if ! ss -ltn | grep -q ':33060 '; then exit 0; fi; sleep 1; done
exit 1'''
        subprocess.run(args,input=script,text=True,check=True)
    print(name,sys.argv[1],flush=True)
items=[('node04','192.168.0.56'),('node03','192.168.0.214'),('node05','192.168.0.196'),('node07','192.168.0.60')]
with ThreadPoolExecutor(4) as ex:
    list(ex.map(pool,[item for item in items if len(sys.argv)<3 or item[0]==sys.argv[2]]))
