"""Serialize the installed node schemas in ComfyUI's native canvas format."""
import json
from uuid import NAMESPACE_URL, uuid5
from graphlib import TopologicalSorter

from engine import ROOT, RUNTIME, write
from shots import make, NAMES
from layout import layout

FOLDER = ROOT / "workflows"


def ports(kind, schema, inputs, key):
    regular, widgets, values = [], [], {}
    for block in ("required", "optional"):
        for name, spec in schema["input"].get(block, {}).items():
            t = spec[0]
            opts = spec[1] if len(spec) > 1 else {}
            if t == "COMFY_AUTOGROW_V3":
                regular.extend([dict(name="values.a", type="FLOAT,INT,BOOLEAN", link=None, label="a"),
                                dict(name="values.b", type="FLOAT,INT,BOOLEAN", link=None, shape=7)])
                continue
            if t == "COMFY_MATCHTYPE_V3":
                t = "STRING"
            if isinstance(t, list) or t == "COMFY_DYNAMICCOMBO_V3":
                t = "COMBO"
            slot = dict(name=name, type=t, link=None)
            if block == "optional":
                slot["shape"] = 7
            if kind != "ComfySwitchNode" or name == "switch":
                is_widget = opts.get("widgetType", t) in ("BOOLEAN","FLOAT","INT","COMBO","STRING")
            else:
                is_widget = False
            if is_widget and not opts.get("forceInput", False):
                value = inputs.get(name, opts.get("default"))
                if isinstance(value, list):
                    value = dict(text="", prompt="", string="", narration="", length=97 if key=="ltx" else 107,
                                 frames_number=97, duration=4.0, switch=True)[name]
                values[name] = value
                if kind == "SaveVideo" and name == "format":
                    values.update({"format.codec": inputs["format.codec"], "format.codec.encoding":"auto"})
                if kind == "SaveVideo" and name == "codec":
                    values[name] = "auto"
                if kind == "SeedVR2TemporalChunk" and name=="chunking_mode":
                    values["chunking_mode.frames_per_chunk"] = inputs["chunking_mode.frames_per_chunk"]
                if kind == "RandomNoise" or (kind == "KSampler" and name=="seed"):
                    values["control_after_generate"] = "fixed"
                slot["widget"] = {"name":name}
                if kind != "SaveVideo":
                    widgets.append(slot)
            else:
                regular.append(slot)
    outs = [dict(name=name, type="STRING" if t == "COMFY_MATCHTYPE_V3" else t,
                 slot_index=i, links=None)
            for i, (name,t) in enumerate(zip(schema["output_name"],schema["output"]))]
    return regular+widgets, outs, values


def build(key, schemas, graph=None, presentation=None):
    if graph is None:
        graph = make(key)
    groups, places, notes = presentation if presentation else layout(key)
    ids = list(TopologicalSorter({i:[v[0] for v in n["inputs"].values() if isinstance(v,list)]
                                  for i,n in graph.items()}).static_order())+list(notes)
    nodes, links = {}, []
    assert set(ids) == set(places)
    for identity in places:
        basic = dict(id=int(identity), order=ids.index(identity), mode=0, flags={}, **places[identity])
        if identity in notes:
            nodes[identity] = dict(**basic, type="Note", inputs=[], outputs=[], properties={},
                                   widgets_values=[notes[identity]])
            continue
        kind = graph[identity]["class_type"]
        ins, outs, fields = ports(kind, schemas[kind], graph[identity]["inputs"], key)
        values = list(fields.values())
        if kind == "OllamaConnectivityV2":
            values.append(None)
        nodes[identity] = dict(**basic, type=kind, inputs=ins, outputs=outs,
                               properties={"Node name for S&R":kind}, widgets_values=values,
                               widgets_values_named=fields)
    for dst, spec in graph.items():
        for name, value in spec["inputs"].items():
            if not isinstance(value, list):
                continue
            src, port = value
            index = next(i for i,slot in enumerate(nodes[dst]["inputs"]) if slot["name"]==name)
            out = nodes[src]["outputs"][port]
            link = len(links) + 1
            out["links"] = (out["links"] or [])+[link]
            nodes[dst]["inputs"][index]["link"] = link
            links.append([link, int(src), port, int(dst), index, out["type"]])
    return dict(id=str(uuid5(NAMESPACE_URL, "qingzhou-local-v1-"+key)), revision=0,
                last_node_id=max(map(int, ids)), last_link_id=len(links), nodes=list(nodes.values()),
                links=links, groups=groups, config={}, version=0.4,
                extra={"ds":{"scale":1.0,"offset":[108,120]},
                       "frontendVersion":"1.62.3"})


def decode(canvas):
    nodes = {n["id"]:n for n in canvas["nodes"]}
    links = {l[0]:l for l in canvas["links"]}
    consumed, result = set(), {}
    for n in nodes.values():
        if n["type"] == "Note":
            continue
        fields = dict(n["widgets_values_named"])
        assert list(fields.values()) == n["widgets_values"][:len(fields)]
        fields.pop("control_after_generate", None)
        if n["type"]=="SaveVideo":
            assert fields.pop("codec") == fields.pop("format.codec.encoding") == "auto"
        for slot, inp in enumerate(n["inputs"]):
            if inp["link"] is None:
                continue
            ident, src, port, dst, index, dtype = links[inp["link"]]
            assert index == slot and dst == n["id"] and ident not in consumed
            output = nodes[src]["outputs"][port]
            assert ident in output["links"] and dtype == output["type"] and dtype in inp["type"].split(",")
            consumed.add(ident)
            fields[inp["name"]] = [str(src), port]
        result[str(n["id"])] = {"class_type":n["type"], "inputs":fields}
    assert consumed == set(links)
    return result


def save():
    FOLDER.mkdir(exist_ok=True)
    check = RUNTIME / "user/default/workflows"
    check.mkdir(exist_ok=True,parents=True)
    schema = json.loads((RUNTIME / "schema.json").read_text("utf8"))
    for key,name in NAMES.items():
        wf = build(key, schema)
        path = FOLDER / (name+".json")
        write(path, wf)
        result = decode(json.loads(path.read_text("utf8")))
        assert result == {i:{"class_type":n["class_type"], "inputs":n["inputs"]} for i,n in make(key).items()}
        write(check / path.name, wf)
        print(name, len(wf["nodes"]), "节点",len(wf["links"]), "连线")


if __name__ == "__main__":
    save()
