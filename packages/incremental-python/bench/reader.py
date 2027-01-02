"""reader.py: the smallest tool that reads a file at its start and answers from that later, in both forms.

    reader.py library ROOT STORE | reader.py serve ROOT

It has one unit, u1, that writes the words of pipeline.txt to out/u1.txt. EDIT=before or after rewrites pipeline.txt right
before or right after this process read it, as an editor could. GIVES=1: the answer also gives the digest of the very bytes
that it read.
"""
import hashlib, importlib.util, json, os, pathlib, sys, time

FORM, ROOT = sys.argv[1], pathlib.Path(sys.argv[2])


def edit(moment):
    if os.environ.get("EDIT") == moment:
        (ROOT / "pipeline.txt").write_text("new words")


edit("before")
READ = (ROOT / "pipeline.txt").read_bytes()
edit("after")
PARAM = {"own": ["param", "u1"]}


def answer(question):
    if "units" in question:
        return {"value": [{"unit": "u1", "needs": []}]}
    if "asks" in question:
        return {"value": {"asks": [PARAM], "complete": True}}
    if "may_keep" in question:
        return "yes"
    full = {"answer": READ.decode(), "rests_on": [{"file": "pipeline.txt"}], "complete": True}
    if os.environ.get("GIVES"):
        full["read"] = {"pipeline.txt": hashlib.sha256(READ).hexdigest()}
    return full


def work(units, say):
    (ROOT / "out").mkdir(exist_ok=True)
    (ROOT / "out/u1.txt").write_bytes(READ)
    time.sleep(0.05)  # the clock of the file system has to move after the last write
    ran = {"unit": "u1", "ended": "done", "asked": [[PARAM, READ.decode()]], "complete": True, "observed_by": "plug-in"}
    say({"ran": {**ran, "outputs": {"out": {"path": "out/u1.txt"}}}})
    say({"done": units["id"]})


class Host:
    def began(self, sink):
        self.sink = sink

    def answer(self, asked):
        return [answer(question) for question in asked]

    def run(self, units):
        work(units, self.sink.say)


if FORM == "library":
    spec = importlib.util.spec_from_file_location("incremental_python", os.environ["LP_LIB"])
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for how, unit, why in module.settle(
        does_run=True, store=sys.argv[3], root=str(ROOT), wanted=[], jobs=1, given=[], accepted=[], command=["cat"],
        name="reader", version="1", host=Host()):
        print(f"{how:<9} {unit}: {why}")
else:
    def say(reply):
        print(json.dumps(reply), flush=True)

    say({"plugin": {"speaks": 3, "name": "reader", "version": "1", "takes": 1}})
    for line in sys.stdin:
        request = json.loads(line)
        if "answer" in request:
            say({"answers": [answer(question) for question in request["answer"]["questions"]]})
        else:
            work(request["run"], say)
