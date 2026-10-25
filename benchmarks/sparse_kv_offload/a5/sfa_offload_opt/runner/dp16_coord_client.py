import json
import urllib.parse
import urllib.request


def read_control():
    with urllib.request.urlopen("http://192.168.0.100:28916/control", timeout=10) as response:
        return json.loads(response.read())


def ready(label, rank):
    query = urllib.parse.urlencode({"label": label, "rank": rank})
    with urllib.request.urlopen("http://192.168.0.100:28916/ready?" + query, timeout=10) as response:
        return json.loads(response.read())["ready"]
